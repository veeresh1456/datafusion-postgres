//! Postgres's jsonb (OID 3802) for a Parquet Variant column.
//!
//! An unshredded Variant is arrow-rs's `VariantArray` storage: a struct of a
//! `metadata` and a `value` binary column (the `arrow.parquet.variant`
//! extension type). It is told by that shape, with or without the extension
//! metadata, which DataFusion drops through a UNION or a VALUES list. Such a
//! column is reported as jsonb, and each value is sent as jsonb text: in the
//! text format as it is (Postgres's jsonb_out), in the binary format after the
//! version byte 1 (jsonb_send). A UTF-8 field tagged `pg.type` = `jsonb` (a
//! parameter a planner reads as jsonb input) is jsonb too, its text sent as it
//! is.
//!
//! The text of a Variant value is the caller's: a jsonb text form fixes key
//! order, spacing and number forms (Postgres sorts keys shorter first), which
//! is no Arrow or Variant rule. The server registers it once with
//! [`set_variant_printer`].

use std::error::Error;
use std::sync::{Arc, OnceLock};

#[cfg(not(feature = "datafusion"))]
use arrow::{array::*, datatypes::*};
#[cfg(feature = "datafusion")]
use datafusion::arrow::{array::*, datatypes::*};

use bytes::{BufMut, BytesMut};
use pgwire::api::results::FieldInfo;
use pgwire::error::{ErrorInfo, PgWireError, PgWireResult};
use pgwire::types::format::FormatOptions;
use pgwire::types::{FromSqlText, ToSqlText};
use postgres_types::{FromSql, IsNull, ToSql, Type};

use crate::datatypes::PG_TYPE_KEY;
use crate::encoder::Encoder;

/// Writes the jsonb text of one Variant value, given its metadata and value
/// bytes, to `out`.
pub type VariantPrinter = fn(metadata: &[u8], value: &[u8], out: &mut String) -> PgWireResult<()>;

static PRINTER: OnceLock<VariantPrinter> = OnceLock::new();

/// Registers the printer of Variant values, once per process. Returns false,
/// keeping the first, if one was registered already.
pub fn set_variant_printer(printer: VariantPrinter) -> bool {
    PRINTER.set(printer).is_ok()
}

/// Whether `data_type` is an unshredded Variant: a struct of exactly a
/// `metadata` and a `value` binary field.
pub fn is_variant_type(data_type: &DataType) -> bool {
    let binary = |t: &DataType| {
        matches!(
            t,
            DataType::Binary | DataType::LargeBinary | DataType::BinaryView
        )
    };
    match data_type {
        DataType::Struct(fields) => {
            fields.len() == 2
                && fields[0].name() == "metadata"
                && fields[1].name() == "value"
                && binary(fields[0].data_type())
                && binary(fields[1].data_type())
        }
        _ => false,
    }
}

/// An unshredded Variant's storage type, the Arrow type of a jsonb value.
pub fn variant_storage_type() -> DataType {
    DataType::Struct(Fields::from(vec![
        Field::new("metadata", DataType::BinaryView, false),
        Field::new("value", DataType::BinaryView, false),
    ]))
}

/// Whether `field` is sent as jsonb: an unshredded Variant, or a UTF-8 field
/// tagged `pg.type` = `jsonb`.
pub fn is_jsonb_field(field: &Field) -> bool {
    let text = matches!(
        field.data_type(),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    );
    is_variant_type(field.data_type())
        || (text
            && field
                .metadata()
                .get(PG_TYPE_KEY)
                .is_some_and(|t| t == "jsonb"))
}

/// A jsonb value's text: as it is in the text format; after the version byte
/// 1 in the binary format, as Postgres's jsonb_send (json's binary is its text).
#[derive(Debug)]
struct JsonbText<'a>(&'a str);

impl ToSql for JsonbText<'_> {
    fn to_sql(
        &self,
        ty: &Type,
        out: &mut BytesMut,
    ) -> Result<IsNull, Box<dyn Error + Sync + Send>> {
        if ty == &Type::JSONB {
            out.put_u8(1);
        }
        out.put_slice(self.0.as_bytes());
        Ok(IsNull::No)
    }

    fn accepts(ty: &Type) -> bool {
        ty == &Type::JSONB || ty == &Type::JSON
    }

    postgres_types::to_sql_checked!();
}

impl ToSqlText for JsonbText<'_> {
    fn to_sql_text(
        &self,
        _ty: &Type,
        out: &mut BytesMut,
        _options: &FormatOptions,
    ) -> Result<IsNull, Box<dyn Error + Sync + Send>> {
        out.put_slice(self.0.as_bytes());
        Ok(IsNull::No)
    }
}

/// A bound json or jsonb parameter's text: as it is in the text format; in
/// the binary format, jsonb's after its version byte 1 (Postgres's jsonb_recv
/// refuses any other version), json's as it is.
#[derive(Debug)]
pub struct JsonbParam(pub String);

impl<'a> FromSql<'a> for JsonbParam {
    fn from_sql(ty: &Type, raw: &'a [u8]) -> Result<Self, Box<dyn Error + Sync + Send>> {
        let text = match (ty == &Type::JSONB, raw.split_first()) {
            (false, _) => raw,
            (true, Some((&1, text))) => text,
            (true, _) => return Err("unsupported jsonb version number".into()),
        };
        Ok(JsonbParam(std::str::from_utf8(text)?.to_owned()))
    }

    fn accepts(ty: &Type) -> bool {
        ty == &Type::JSONB || ty == &Type::JSON
    }
}

impl<'a> FromSqlText<'a> for JsonbParam {
    fn from_sql_text(
        _ty: &Type,
        input: &'a [u8],
        _options: &FormatOptions,
    ) -> Result<Self, Box<dyn Error + Sync + Send>> {
        Ok(JsonbParam(std::str::from_utf8(input)?.to_owned()))
    }
}

fn encode_error(message: impl Into<String>) -> PgWireError {
    PgWireError::UserError(Box::new(ErrorInfo::new(
        "ERROR".to_owned(),
        "XX000".to_owned(),
        message.into(),
    )))
}

/// Row `idx` of a binary array of any of Arrow's three binary layouts.
fn bytes_at(array: &ArrayRef, idx: usize) -> Option<&[u8]> {
    let any = array.as_any();
    if let Some(a) = any.downcast_ref::<BinaryViewArray>() {
        return Some(a.value(idx));
    }
    if let Some(a) = any.downcast_ref::<BinaryArray>() {
        return Some(a.value(idx));
    }
    any.downcast_ref::<LargeBinaryArray>().map(|a| a.value(idx))
}

/// Row `idx` of a string array of any of Arrow's three string layouts.
fn str_at(array: &ArrayRef, idx: usize) -> Option<&str> {
    let any = array.as_any();
    if let Some(a) = any.downcast_ref::<StringViewArray>() {
        return Some(a.value(idx));
    }
    if let Some(a) = any.downcast_ref::<StringArray>() {
        return Some(a.value(idx));
    }
    any.downcast_ref::<LargeStringArray>().map(|a| a.value(idx))
}

/// Encodes row `idx` of a jsonb column (a Variant struct, or text) as jsonb.
pub(crate) fn encode_jsonb<T: Encoder>(
    encoder: &mut T,
    arr: &Arc<dyn Array>,
    idx: usize,
    pg_field: &FieldInfo,
) -> PgWireResult<()> {
    if arr.is_null(idx) {
        return encoder.encode_field(&None::<&str>, pg_field);
    }
    if let Some(text) = str_at(arr, idx) {
        return encoder.encode_field(&JsonbText(text), pg_field);
    }
    let Some(variant) = arr.as_any().downcast_ref::<StructArray>() else {
        return Err(encode_error(format!(
            "a jsonb column of type {} is neither a Variant nor text",
            arr.data_type()
        )));
    };
    let (Some(metadata), Some(value)) = (
        bytes_at(variant.column(0), idx),
        bytes_at(variant.column(1), idx),
    ) else {
        return Err(encode_error(
            "a Variant's metadata and value are not binary",
        ));
    };
    let Some(printer) = PRINTER.get() else {
        return Err(encode_error("no Variant printer is registered"));
    };
    let mut text = String::new();
    printer(metadata, value, &mut text)?;
    encoder.encode_field(&JsonbText(&text), pg_field)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use pgwire::api::results::FieldFormat;

    use super::*;
    use crate::datatypes::field_into_pg_type;
    use crate::encoder::encode_value;

    /// Keeps the one value's bytes as the format sends them; `None` for NULL.
    #[derive(Default)]
    struct BytesEncoder(Option<Vec<u8>>);

    impl Encoder for BytesEncoder {
        type Item = Option<Vec<u8>>;

        fn encode_field<V>(&mut self, value: &V, pg_field: &FieldInfo) -> PgWireResult<()>
        where
            V: ToSql + ToSqlText + Sized,
        {
            let mut bytes = BytesMut::new();
            let ty = pg_field.datatype();
            let null = match pg_field.format() {
                FieldFormat::Text => value.to_sql_text(ty, &mut bytes, &FormatOptions::default()),
                FieldFormat::Binary => value.to_sql(ty, &mut bytes),
            }
            .unwrap();
            self.0 = matches!(null, IsNull::No).then(|| bytes.to_vec());
            Ok(())
        }

        fn take_row(&mut self) -> Self::Item {
            self.0.take()
        }
    }

    /// A stand-in printer: the value bytes are the text.
    fn printer(_metadata: &[u8], value: &[u8], out: &mut String) -> PgWireResult<()> {
        out.push_str(std::str::from_utf8(value).map_err(|e| encode_error(e.to_string()))?);
        Ok(())
    }

    fn encoded(
        field: &Field,
        array: &ArrayRef,
        idx: usize,
        format: FieldFormat,
    ) -> Option<Vec<u8>> {
        let pg_type = field_into_pg_type(&Arc::new(field.clone())).unwrap();
        assert_eq!(pg_type, Type::JSONB);
        let pg_field = FieldInfo::new("v".into(), None, None, pg_type, format);
        let mut encoder = BytesEncoder::default();
        encode_value(&mut encoder, array, idx, field, &pg_field).unwrap();
        encoder.take_row()
    }

    /// A Variant column is jsonb (3802): its text as the printer writes it in
    /// the text format, after the version byte 1 in the binary format (Postgres's
    /// jsonb_out and jsonb_send); a SQL NULL is NULL, never the value under it.
    #[test]
    fn variant_is_jsonb_in_text_and_binary() {
        set_variant_printer(printer);
        let fields = Fields::from(vec![
            Field::new("metadata", DataType::BinaryView, false),
            Field::new("value", DataType::BinaryView, false),
        ]);
        let array: ArrayRef = Arc::new(StructArray::new(
            fields.clone(),
            vec![
                Arc::new(BinaryViewArray::from(vec![&b"m"[..], &b"m"[..]])) as ArrayRef,
                Arc::new(BinaryViewArray::from(vec![&br#"{"a": 1}"#[..], &b"x"[..]])),
            ],
            Some(vec![true, false].into()),
        ));
        let field = Field::new("v", DataType::Struct(fields), true);

        let text = encoded(&field, &array, 0, FieldFormat::Text);
        assert_eq!(text.as_deref(), Some(&br#"{"a": 1}"#[..]));
        let binary = encoded(&field, &array, 0, FieldFormat::Binary);
        assert_eq!(binary, Some([&[1u8][..], &br#"{"a": 1}"#[..]].concat()));
        assert_eq!(encoded(&field, &array, 1, FieldFormat::Binary), None);
    }

    /// A text field tagged `pg.type` = `jsonb` is jsonb, its text sent as it is.
    #[test]
    fn jsonb_tagged_text_is_jsonb() {
        let field = Field::new("p", DataType::Utf8, true).with_metadata(HashMap::from([(
            PG_TYPE_KEY.to_string(),
            "jsonb".to_string(),
        )]));
        assert!(is_jsonb_field(&field));
        let array: ArrayRef = Arc::new(StringArray::from(vec!["[1]"]));
        let binary = encoded(&field, &array, 0, FieldFormat::Binary);
        assert_eq!(binary, Some([&[1u8][..], &b"[1]"[..]].concat()));
    }

    /// A bound jsonb parameter reads its text in either format, and refuses a
    /// binary jsonb of another version.
    #[test]
    fn jsonb_parameter_text() {
        let binary = JsonbParam::from_sql(&Type::JSONB, b"\x01{\"a\": 1}").unwrap();
        assert_eq!(binary.0, r#"{"a": 1}"#);
        assert!(JsonbParam::from_sql(&Type::JSONB, b"\x02{}").is_err());
        assert_eq!(JsonbParam::from_sql(&Type::JSON, b"[1]").unwrap().0, "[1]");
        let text = JsonbParam::from_sql_text(&Type::JSONB, b"[1]", &FormatOptions::default());
        assert_eq!(text.unwrap().0, "[1]");
    }

    /// A shredded Variant, or a struct of the same names but not binary, stays
    /// a composite.
    #[test]
    fn other_structs_stay_composite() {
        let shredded = DataType::Struct(Fields::from(vec![
            Field::new("metadata", DataType::BinaryView, false),
            Field::new("value", DataType::BinaryView, true),
            Field::new("typed_value", DataType::Int64, true),
        ]));
        assert!(!is_variant_type(&shredded));
        let named = DataType::Struct(Fields::from(vec![
            Field::new("metadata", DataType::Utf8, false),
            Field::new("value", DataType::Utf8, false),
        ]));
        assert!(!is_variant_type(&named));
        assert_eq!(
            crate::datatypes::into_pg_type(&named).unwrap().oid(),
            Type::RECORD.oid()
        );
    }
}
