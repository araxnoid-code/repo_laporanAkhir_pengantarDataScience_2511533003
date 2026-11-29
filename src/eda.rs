use plotters::{
    backend::BitMapBackend,
    chart::ChartBuilder,
    coord::ranged1d::IntoSegmentedCoord,
    drawing::IntoDrawingArea,
    element::{Circle, EmptyElement, Text},
    series::{Histogram, LineSeries, PointSeries},
    style::{
        Color, IntoFont,
        full_palette::{BLACK, RED, WHITE},
    },
};
use polars::{
    datatypes::DataType,
    frame::DataFrame,
    io::{
        SerReader,
        csv::read::{CsvParseOptions, CsvReadOptions},
    },
    lazy::{
        dsl::{col, lit, when},
        frame::IntoLazy,
    },
    prelude::{NULL, QuantileMethod},
};

pub fn eda() {
    let df = CsvReadOptions::default()
        .with_parse_options(CsvParseOptions::default().with_separator(b';'))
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

    let features = [
        "age",
        "gender",
        "polyuria",
        "polydipsia",
        "sudden_weight_loss",
        "weakness",
        "polyphagia",
        "genital_thrush",
        "visual_blurring",
        "itching",
        "irritability",
        "delayed_healing",
        "partial_paresis",
        "muscle_stiffness",
        "alopecia",
        "obesity",
    ];

    // Show Data
    // println!("{}", df);

    // DISTRIBUTION
    // // AGE
    // let age_column = df.column("age").unwrap();
    // let ages_column = get_col_as_vec(&df, "age");
    // println!("{:?}", ages_column);
    // scatter_plot(&ages_column, "ages_sp.png", "Age Scatter Plot", "", "age").unwrap();

    //     let mean = age_column
    //         .mean_reduce()
    //         .unwrap()
    //         .value()
    //         .try_extract::<f64>()
    //         .unwrap();
    //
    //     let variance = age_column
    //         .var_reduce(0)
    //         .unwrap()
    //         .value()
    //         .try_extract::<f64>()
    //         .unwrap();
    //
    //     let min = age_column
    //         .min_reduce()
    //         .unwrap()
    //         .value()
    //         .try_extract::<i64>()
    //         .unwrap();
    //
    //     let max = age_column
    //         .max_reduce()
    //         .unwrap()
    //         .value()
    //         .try_extract::<i64>()
    //         .unwrap();
    //
    //     println!("mean: {}", mean);
    //     println!("variance: {}", variance);
    //     println!("min: {}", min);
    //     println!("max: {}", max);
    //     normal_curve(
    //         mean as f32,
    //         variance as f32,
    //         min as f32,
    //         max as f32,
    //         "age_distribution.png",
    //         "age distribution",
    //     )
    //     .unwrap();

    // // OTHER FEATURES
    // for f in features[1..].iter() {
    //     count_then_kurva_batang(
    //         &df,
    //         f,
    //         &format!("image/{}_kurva_batang.png", f),
    //         f,
    //         "",
    //         "Jumlah",
    //     );
    // }

    // CHI-SQUARE
    let age_column = df.column("age").unwrap();

    let q1 = age_column
        .quantile_reduce(0.25, QuantileMethod::Linear)
        .unwrap()
        .value()
        .try_extract::<f64>()
        .unwrap();

    let q2 = age_column
        .quantile_reduce(0.5, QuantileMethod::Linear)
        .unwrap()
        .value()
        .try_extract::<f64>()
        .unwrap();

    let q3 = age_column
        .quantile_reduce(0.75, QuantileMethod::Linear)
        .unwrap()
        .value()
        .try_extract::<f64>()
        .unwrap();

    let quartile_age = df
        .clone()
        .lazy()
        .with_columns([when(col("age").lt(lit(q1)))
            .then(lit("Q1"))
            .when(col("age").lt(lit(q2)))
            .then(lit("Q2"))
            .when(col("age").lt(lit(q3)))
            .then(lit("Q3"))
            .otherwise(lit("Q4"))
            .alias("kuartil")])
        .collect()
        .unwrap();

    println!("\nage");
    let mut total = 0.;
    let mut value = [[0., 0.], [0., 0.], [0., 0.], [0., 0.]]; // quartile_len x count_count = 4 x 2
    let mut total_baris = [0., 0., 0., 0.];
    let mut total_kolom = [0., 0.];
    for q_i in 0..4 {
        let kuartil = format!("Q{}", q_i + 1);
        for c_i in 0..2 {
            let filter = quartile_age
                .clone()
                .lazy()
                .filter(
                    col("kuartil")
                        .eq(lit(kuartil.clone()))
                        .and(col("class").eq(lit(c_i as i32))),
                )
                .collect()
                .unwrap();

            value[q_i][c_i] = filter.shape().0 as f32;
            total_baris[q_i] += filter.shape().0 as f32;
            total_kolom[c_i] += filter.shape().0 as f32;
            total += filter.shape().0 as f32;
        }
    }

    println!("total_kolom {total_kolom:?}\ntotal_baris:{total_baris:?}\ntotal:{total}");
    let mut e = [[0., 0.], [0., 0.], [0., 0.], [0., 0.]];
    for q_i in 0..4 {
        for c_i in 0..2 {
            e[q_i][c_i] = (total_baris[q_i] * total_kolom[c_i]) / total;
        }
    }

    let mut x = 0.;
    for i in 0..4 {
        for ii in 0..2 {
            x += (value[i][ii] - e[i][ii]).powi(2) / e[i][ii];
        }
    }

    println!("chi-square: {}", x);

    for f in features[1..].iter() {
        println!("\n{}", f);
        let mut total = 0.;
        let mut total_kolom = [0., 0.];
        let mut total_baris = [0., 0.];
        let mut value = [[0., 0.], [0., 0.]];

        for c_idx in 0..2 {
            for f_idx in 0..2 {
                let filter = df
                    .clone()
                    .lazy()
                    .filter(
                        col(*f)
                            .eq(lit(f_idx as i32))
                            .and(col("class").eq(lit(c_idx as i32))),
                    )
                    .collect()
                    .unwrap();

                value[c_idx][f_idx] = filter.shape().0 as f32;
                total_baris[c_idx] += filter.shape().0 as f32;
                total_kolom[f_idx] += filter.shape().0 as f32;
                total += filter.shape().0 as f32;
            }
        }

        println!("total_kolom {total_kolom:?}\ntotal_baris:{total_baris:?}\ntotal:{total}");

        let mut e = [[0., 0.], [0., 0.]];
        for i in 0..2 {
            for ii in 0..2 {
                e[i][ii] = (total_baris[i] * total_kolom[ii]) / total;
            }
        }

        let mut x = 0.;
        for c in 0..2 {
            for r in 0..2 {
                x += (value[c][r] - e[c][r]).powi(2) / e[c][r];
            }
        }

        println!("chi-square: {}", x);
    }

    // println!("{}", chi_square);
}

fn count_then_kurva_batang(
    df: &DataFrame,
    col_name: &str,
    path: &str,
    caption: &str,
    x_desc: &str,
    y_desc: &str,
) {
    let count_df = df
        .clone()
        .lazy()
        .select([col(col_name).value_counts(true, true, "count", false)])
        .collect()
        .unwrap();

    let unnest = count_df.unnest([col_name], None).unwrap();
    let count = unnest.column("count").unwrap();
    let value: Vec<f32> = count
        .u32()
        .unwrap()
        .into_no_null_iter()
        .map(|x| x as f32)
        .collect();

    kurva_batang(&value, path, caption, x_desc, y_desc).unwrap();
}

fn kurva_batang(
    data: &[f32],
    path: &str,
    caption: &str,
    x_desc: &str,
    y_desc: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut max = 0f32;
    data.iter().for_each(|x| {
        max = (*x as f32).max(max);
    });

    let root = BitMapBackend::new(path, (640, 480)).into_drawing_area();
    root.fill(&WHITE).unwrap();

    let mut chart = ChartBuilder::on(&root)
        .caption(caption, &BLACK)
        .x_label_area_size(30)
        .y_label_area_size(50)
        //
        .build_cartesian_2d((0u32..data.len() as u32).into_segmented(), 0f32..max * 1.2)?;

    chart
        .configure_mesh()
        .x_desc(x_desc)
        .y_desc(y_desc)
        .disable_x_mesh()
        .y_labels(4)
        .draw()?;
    //

    chart.draw_series(
        Histogram::vertical(&chart)
            .style(RED.filled())
            .data(data.iter().enumerate().map(|(i, x)| (i as u32, *x))),
    )?;

    root.present()?;

    Ok(())
}

fn normal_curve(
    mean: f32,
    var: f32,
    min: f32,
    max: f32,
    path: &str,
    caption: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let root = BitMapBackend::new(path, (640, 480)).into_drawing_area();
    root.fill(&WHITE)?;

    let scalar = 1. / (2. * 3.14 * var).sqrt();

    let mut chart = ChartBuilder::on(&root)
        .caption(caption, ("sans-serif", 15).into_font())
        .x_label_area_size(30)
        .y_label_area_size(40)
        .build_cartesian_2d(min..max, 0f32..scalar * 1.2)?;

    chart.configure_mesh().x_labels(10).y_labels(10).draw()?;

    chart
        .draw_series(LineSeries::new(
            (min as i32..max as i32).map(|x| {
                let x = x as f32;
                (x, scalar * ((x - mean).powi(2) / (2.0 * var)).exp().recip())
            }),
            &RED,
        ))
        .unwrap();

    root.present()?;

    Ok(())
}

fn scatter_plot(
    list: &[i64],
    path: &str,
    caption: &str,
    x_desc: &str,
    y_desc: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut max_y = 0f32;
    list.iter().for_each(|x| {
        max_y = (*x as f32).max(max_y);
    });
    let vector = list.iter().enumerate().map(|(i, x)| {
        let x = *x as f32;
        (i as f32, x)
    });

    let root = BitMapBackend::new(path, (640, 480)).into_drawing_area();
    root.fill(&WHITE)?;

    let mut chart = ChartBuilder::on(&root)
        .caption(caption, ("sans-serif", 15).into_font())
        .x_label_area_size(20)
        .y_label_area_size(40)
        .build_cartesian_2d(0f32..(list.len() as f32 + 2.5), 0f32..max_y + 2.5)?;

    chart
        .configure_mesh()
        .x_labels(10)
        .y_labels(10)
        .y_desc(y_desc)
        .x_desc(x_desc)
        .draw()?;

    chart.draw_series(PointSeries::of_element(vector, 2, &RED, &|c, s, st| {
        return EmptyElement::at(c)
            + Circle::new((0, 0), s, st.filled())
            + Text::new(format!("{:?}", c), (10, 0), ("sans-serif", 0).into_font());
    }))?;

    root.present()?;

    Ok(())
}

fn get_col_as_vec(df: &DataFrame, col: &str) -> Vec<i64> {
    df.column(col)
        .unwrap()
        .i64()
        .unwrap()
        .into_no_null_iter()
        .collect::<Vec<i64>>()
}
