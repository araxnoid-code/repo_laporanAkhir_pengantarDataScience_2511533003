use crate::data_preparation::data_preparation;
use plotters::{
    backend::BitMapBackend,
    chart::ChartBuilder,
    coord::combinators::IntoLinspace,
    drawing::IntoDrawingArea,
    series::LineSeries,
    style::full_palette::{BLACK, BLUE, RED, WHITE},
};
use polars::{prelude::NamedFrom, series::Series};
use pzeudo::{
    Adam, ArrayRef, ArrayStorage, Contiguous, ContiguousType, Dropout, EpochBuilder, EvalPhase,
    Linear, Module, ModuleBuilder, OptimizerTrait, ReqGrad, ReqNoGrad, SaveParamsTrait, Tensor,
    TensorTrait, TrainPhase, WeightInit, cross_entropy_loss, relu, softmax, softmax_cross_entropy,
};

pub struct DLModel {
    pub linear_a: Linear<f32>,
    pub linear_b: Linear<f32>,
    pub linear_c: Linear<f32>,
    pub linear_d: Linear<f32>,
    pub optimizer: Adam<f32>,
}

pub fn model_fn() {
    let ((training, training_label), (eval, eval_label), (_, _)) =
        get_data_frame_to_subset_to_vec();

    let mut module_builder: ModuleBuilder<f32> = ModuleBuilder::new(42);
    let mut model_builder = module_builder.model_builder();

    let model = DLModel {
        linear_a: Linear::new(10, 64, WeightInit::HeOut, &mut model_builder).unwrap(),

        linear_b: Linear::new(64, 32, WeightInit::HeIn, &mut model_builder).unwrap(),

        linear_c: Linear::new(32, 16, WeightInit::HeIn, &mut model_builder).unwrap(),

        linear_d: Linear::new(16, 2, WeightInit::HeIn, &mut model_builder).unwrap(),

        optimizer: Adam::new(0.001, model_builder).unwrap(),
    };

    let training_dataset =
        Tensor::param_from_vector_with_shape(training, &[10, 416], &module_builder, ReqNoGrad)
            .unwrap();
    let training_label =
        Tensor::param_from_vector_with_shape(training_label, &[416, 2], &module_builder, ReqNoGrad)
            .unwrap();

    let eval_dataset =
        Tensor::param_from_vector_with_shape(eval, &[10, 52], &module_builder, ReqNoGrad).unwrap();
    let eval_label =
        Tensor::param_from_vector_with_shape(eval_label, &[52, 2], &module_builder, ReqNoGrad)
            .unwrap();

    let mut module: Module<f32, DLModel> = module_builder.build(model);

    let mut training_loss = vec![];
    let mut training_acc = vec![];
    let mut eval_loss = vec![];
    let mut eval_acc = vec![];

    let epoch_builder = EpochBuilder::new(
        500,
        (
            (training_dataset, training_label),
            (eval_dataset, eval_label),
        ),
    );

    module
        .epoch(epoch_builder, |epoch, _module, model, (train, eval)| {
            println!("epoch: {}", epoch);

            let x = model.linear_a.forward(&train.0.t()?, ReqGrad)?;

            let x = relu(&x, ReqGrad)?;

            let x = model.linear_b.forward(&x, ReqGrad)?;

            let x = relu(&x, ReqGrad)?;

            let x = model.linear_c.forward(&x, ReqGrad)?;
            let x = relu(&x, ReqGrad)?;

            let x = model.linear_d.forward(&x, ReqGrad)?;

            let soft = softmax(&x, 1, ReqGrad)?;

            let cross = cross_entropy_loss(&train.1, &soft, ReqGrad)?;
            let loss = cross.div_scalar(train.0.get_shape()[1] as f32, ReqGrad)?;
            println!("training {}", loss);

            loss.backward()?;
            model.optimizer.optim()?;
            model.optimizer.zero_grad();

            let storage = soft.get_storage().borrow();

            let loss_val = storage
                .get_as_array_ref::<Contiguous>(loss.get_array_idx(), ContiguousType::Arr)?;
            training_loss.push((epoch as f32, loss_val.data[0]));

            let label_arr = storage
                .get_as_array_ref::<Contiguous>(train.1.get_array_idx(), ContiguousType::Arr)?
                .data;
            let pred_arr = storage
                .get_as_array_ref::<Contiguous>(soft.get_array_idx(), ContiguousType::Arr)?
                .data;

            let acc = correctness(pred_arr, label_arr);
            println!("correct/total : {}/{}", acc, label_arr.len() / 2);
            training_acc.push((epoch as f32, acc as f32 / (label_arr.len() as f32 / 2.)));

            drop(storage);

            let x = model.linear_a.forward(&eval.0.t()?, ReqNoGrad)?;

            let x = relu(&x, ReqNoGrad)?;

            let x = model.linear_b.forward(&x, ReqNoGrad)?;

            let x = relu(&x, ReqNoGrad)?;

            let x = model.linear_c.forward(&x, ReqNoGrad)?;
            let x = relu(&x, ReqNoGrad)?;

            let x = model.linear_d.forward(&x, ReqNoGrad)?;

            let soft = softmax(&x, 1, ReqNoGrad)?;

            let cross = cross_entropy_loss(&eval.1, &soft, ReqNoGrad)?;
            let loss = cross.div_scalar(eval.1.get_shape()[1] as f32, ReqNoGrad)?;
            println!("testing {}", loss);

            let storage = soft.get_storage().borrow();

            let loss_val = storage
                .get_as_array_ref::<Contiguous>(loss.get_array_idx(), ContiguousType::Arr)?;
            eval_loss.push((epoch as f32, loss_val.data[0]));

            let label_arr = storage
                .get_as_array_ref::<Contiguous>(eval.1.get_array_idx(), ContiguousType::Arr)?
                .data;
            let pred_arr = storage
                .get_as_array_ref::<Contiguous>(soft.get_array_idx(), ContiguousType::Arr)?
                .data;

            let acc = correctness(pred_arr, label_arr);
            println!("correct/total : {}/{}", acc, label_arr.len() / 2);
            eval_acc.push((epoch as f32, acc as f32 / (label_arr.len() as f32 / 2.)));

            drop(storage);

            println!("");
            _module.reset();
            Ok(())
        })
        .unwrap();

    let model = module.get_model();
    model.optimizer.save_params("params/params.json").unwrap();
}

fn training_eval_grafik(
    training: &[(f32, f32)],
    eval: &[(f32, f32)],
    path: &str,
    caption: &str,
    y_desc: &str,
) {
    let mut max = 0f32;
    training.iter().zip(eval).for_each(|(a, b)| {
        max = a.1.max(max);
        max = b.1.max(max);
    });

    let root = BitMapBackend::new(path, (640, 480)).into_drawing_area();
    root.fill(&WHITE).unwrap();

    let mut chart = ChartBuilder::on(&root)
        .caption(caption, &BLACK)
        .x_label_area_size(40)
        .y_label_area_size(50)
        .build_cartesian_2d(0f32..training.len() as f32, 0f32..max)
        .unwrap();

    chart
        .configure_mesh()
        .x_labels(10)
        .y_labels(10)
        .x_desc("epoch")
        .y_desc(y_desc)
        .draw()
        .unwrap();

    chart
        .draw_series(LineSeries::new(
            training.iter().map(|(e, x)| (*e, *x)),
            &BLUE,
        ))
        .unwrap();

    chart
        .draw_series(LineSeries::new(eval.iter().map(|(e, x)| (*e, *x)), &RED))
        .unwrap();

    root.present().unwrap();
}

pub fn correctness(pred: &[f32], label: &[f32]) -> i32 {
    let mut correct = 0;
    for i in 0..(pred.len() / 2) {
        let chunk_pred = &pred[i * 2..(i * 2) + 2];
        let chunk_label = &label[i * 2..(i * 2) + 2];

        if chunk_pred[0] > chunk_pred[1] {
            if chunk_label[0] == 1. {
                correct += 1;
            } else {
            }
        } else {
            if chunk_label[1] == 1. {
                correct += 1;
            } else {
            }
        };
    }
    correct
}

pub fn get_data_frame_to_subset_to_vec() -> (
    (Vec<f32>, Vec<f32>),
    (Vec<f32>, Vec<f32>),
    (Vec<f32>, Vec<f32>),
) {
    let features = [
        "age",
        "polyuria",
        "polydipsia",
        "weakness",
        "polyphagia",
        "visual_blurring",
        "irritability",
        "partial_paresis",
        "alopecia",
        "sudden_weight_loss",
    ];

    let df = data_preparation();
    let train_size = df.height() as f32 * 0.8;
    let val_size = df.height() as f32 * 0.1;

    let training = df.slice(0, train_size as usize);

    let eval = df.slice(train_size as i64, val_size as usize);

    let testing = df.slice((train_size + val_size) as i64, val_size as usize);

    let mut training_vec = Vec::<f32>::with_capacity(416 * 10);
    let mut eval_vec = Vec::<f32>::with_capacity(52 * 10);
    let mut testing_vec = Vec::<f32>::with_capacity(52 * 10);
    for feature in features {
        let train = training
            .column(feature)
            .unwrap()
            .i64()
            .unwrap()
            .no_null_iter()
            .map(|x| x as f32)
            .collect::<Vec<f32>>();
        training_vec.extend(train);

        let e = eval
            .column(feature)
            .unwrap()
            .i64()
            .unwrap()
            .no_null_iter()
            .map(|x| x as f32)
            .collect::<Vec<f32>>();
        eval_vec.extend(e);

        let test = testing
            .column(feature)
            .unwrap()
            .i64()
            .unwrap()
            .no_null_iter()
            .map(|x| x as f32)
            .collect::<Vec<f32>>();
        testing_vec.extend(test);
    }

    let mut training_label = Vec::<f32>::with_capacity(416 * 2);
    training
        .column("class")
        .unwrap()
        .i64()
        .unwrap()
        .no_null_iter()
        .for_each(|c| {
            if c == 0 {
                training_label.push(1.);
                training_label.push(0.);
            } else {
                training_label.push(0.);
                training_label.push(1.);
            }
        });

    let mut eval_label = Vec::<f32>::with_capacity(52 * 2);
    eval.column("class")
        .unwrap()
        .i64()
        .unwrap()
        .no_null_iter()
        .for_each(|c| {
            if c == 0 {
                eval_label.push(1.);
                eval_label.push(0.);
            } else {
                eval_label.push(0.);
                eval_label.push(1.);
            }
        });

    let mut testing_label = Vec::<f32>::with_capacity(52 * 2);
    testing
        .column("class")
        .unwrap()
        .i64()
        .unwrap()
        .no_null_iter()
        .for_each(|c| {
            if c == 0 {
                testing_label.push(1.);
                testing_label.push(0.);
            } else {
                testing_label.push(0.);
                testing_label.push(1.);
            }
        });

    (
        (training_vec, training_label),
        (eval_vec, eval_label),
        (testing_vec, testing_label),
    )
}
