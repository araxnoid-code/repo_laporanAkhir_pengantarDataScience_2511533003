use pzeudo::{
    Adam, Contiguous, ContiguousType, EpochBuilder, Linear, ModuleBuilder, ReqNoGrad, Tensor,
    TensorTrait, WeightInit, cross_entropy_loss, relu, softmax,
};

use crate::model::{DLModel, correctness, get_data_frame_to_subset_to_vec};

pub fn saved_model() {
    let ((_, _), (_, _), (testing, testing_label)) = get_data_frame_to_subset_to_vec();

    let mut module_builder: ModuleBuilder<f32> = ModuleBuilder::new(42);
    let mut model_builder = module_builder.model_builder();
    model_builder
        .load_params("saved/params/params.json")
        .unwrap();

    let model = DLModel {
        linear_a: Linear::new(10, 64, WeightInit::HeOut, &mut model_builder).unwrap(),

        linear_b: Linear::new(64, 32, WeightInit::HeIn, &mut model_builder).unwrap(),

        linear_c: Linear::new(32, 16, WeightInit::HeIn, &mut model_builder).unwrap(),

        linear_d: Linear::new(16, 2, WeightInit::HeIn, &mut model_builder).unwrap(),

        optimizer: Adam::new(0.001, model_builder).unwrap(),
    };

    let testing_dataset =
        Tensor::param_from_vector_with_shape(testing, &[10, 52], &module_builder, ReqNoGrad)
            .unwrap();
    let testing_label =
        Tensor::param_from_vector_with_shape(testing_label, &[52, 2], &module_builder, ReqNoGrad)
            .unwrap();

    let epoch_builder = EpochBuilder::new(1, (testing_dataset, testing_label));

    let mut module = module_builder.build(model);

    module
        .epoch(epoch_builder, |_, _module, model, (train, label)| {
            println!("Testing Dataset");

            let x = model.linear_a.forward(&train.t()?, ReqNoGrad)?;

            let x = relu(&x, ReqNoGrad)?;

            let x = model.linear_b.forward(&x, ReqNoGrad)?;

            let x = relu(&x, ReqNoGrad)?;

            let x = model.linear_c.forward(&x, ReqNoGrad)?;
            let x = relu(&x, ReqNoGrad)?;

            let x = model.linear_d.forward(&x, ReqNoGrad)?;

            let soft = softmax(&x, 1, ReqNoGrad)?;

            let cross = cross_entropy_loss(&label, &soft, ReqNoGrad)?;
            let loss = cross.div_scalar(train.get_shape()[1] as f32, ReqNoGrad)?;
            println!("loss {}", loss);

            let storage = soft.get_storage().borrow();

            let label_arr = storage
                .get_as_array_ref::<Contiguous>(label.get_array_idx(), ContiguousType::Arr)?
                .data;
            let pred_arr = storage
                .get_as_array_ref::<Contiguous>(soft.get_array_idx(), ContiguousType::Arr)?
                .data;

            let (tp, tn, fp, fne, acc) = correctness_and_cmatrik(pred_arr, label_arr);
            println!("correct/total : {}/{}", acc, label_arr.len() / 2);

            println!("{tp}, {tn}, {fp}, {fne}");
            let precision = tp / (tp + fp);
            let recall = tp / (tp + fne);
            let f1_score = 2. * ((precision * recall) / (precision + recall));
            println!(
                "precision: {}\nrecall: {}\nf1-score: {}",
                precision, recall, f1_score
            );

            Ok(())
        })
        .unwrap();
}

pub fn correctness_and_cmatrik(pred: &[f32], label: &[f32]) -> (f32, f32, f32, f32, i32) {
    let mut tp = 0;
    let mut tn = 0;
    let mut fp = 0;
    let mut fne = 0;

    let mut correct = 0;
    for i in 0..(pred.len() / 2) {
        let chunk_pred = &pred[i * 2..(i * 2) + 2];
        let chunk_label = &label[i * 2..(i * 2) + 2];

        if chunk_pred[0] > chunk_pred[1] {
            if chunk_label[0] == 1. {
                correct += 1;
                tn += 1;
            } else {
                fne += 1;
            }
        } else {
            if chunk_label[1] == 1. {
                correct += 1;
                tp += 1;
            } else {
                fp += 1;
            }
        };
    }

    (tp as f32, tn as f32, fp as f32, fne as f32, correct)
}
