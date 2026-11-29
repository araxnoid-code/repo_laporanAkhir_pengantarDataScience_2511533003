use polars::{
    chunked_array::ops::SortMultipleOptions,
    datatypes::DataType,
    frame::UniqueKeepStrategy,
    io::{SerReader, csv::read::CsvReadOptions},
    lazy::{
        dsl::{col, lit, when},
        frame::IntoLazy,
    },
    prelude::NULL,
    prelude::*,
    *,
};

pub fn data_preparation() -> DataFrame {
    let df = CsvReadOptions::default()
        .with_parse_options(polars::io::csv::read::CsvParseOptions::default().with_separator(b';'))
        .try_into_reader_with_file_path(Some("diabetes_data.csv".into()))
        .unwrap()
        .finish()
        .unwrap();

    // encoding gender
    let df = df
        .lazy()
        .with_column(
            when(col("gender").eq(lit("Male")))
                .then(lit(0i64))
                .when(col("gender").eq(lit("Female")))
                .then(lit(1i64))
                .otherwise(lit(NULL))
                .cast(DataType::Int64)
                .alias("gender"),
        )
        .collect()
        .unwrap();

    // // DUPLIKASI
    // // // Check Duplikasi
    // let duplikat = df.is_duplicated().unwrap();
    // // // filer data duplikat
    // let df_filter = df.filter(&duplikat).unwrap();
    // println!("{:?}", df_filter);

    // DUPLIKASI
    // Check
    //     let unique_df = df
    //         .unique_stable(None, UniqueKeepStrategy::First, None)
    //         .unwrap();
    //
    //     println!("Total rows: {}", df.height());
    //     println!("Unique combinations: {}", unique_df.height());
    //     println!(
    //         "Repeated observations: {}",
    //         df.height() - unique_df.height()
    //     );
    //
    //     let frequency = df
    //         .clone()
    //         .lazy()
    //         .group_by([col("*")])
    //         .agg([len().alias("frequency")])
    //         .sort(
    //             ["frequency"],
    //             SortMultipleOptions::default().with_order_descending(true),
    //         )
    //         .collect()
    //         .unwrap();

    // Memilih feature top-10
    let df = df
        .lazy()
        .select([
            col("age"),
            col("polyuria"),
            col("polydipsia"),
            col("weakness"),
            col("polyphagia"),
            col("visual_blurring"),
            col("irritability"),
            col("partial_paresis"),
            col("alopecia"),
            col("sudden_weight_loss"),
            col("class"),
        ])
        .collect()
        .unwrap();

    // Shuffle
    let df = df
        .sample_frac(&Series::new("".into(), &[1.]), false, Some(true), Some(42))
        .unwrap();

    df
}
