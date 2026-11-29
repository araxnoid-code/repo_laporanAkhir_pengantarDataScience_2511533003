mod data_preparation;
mod eda;
mod model;
mod saved_model;
use std::sync::Arc;

use axum::{Json, Router, routing::post};
use pzeudo::{
    Adam, Contiguous, ContiguousType, EpochBuilder, Linear, Module, ModuleBuilder, ReqNoGrad,
    Tensor, TensorTrait, WeightInit, relu, softmax,
};
use serde::Deserialize;
use tokio::sync::Mutex;
use tower_http::cors::CorsLayer;

use crate::model::DLModel;

#[derive(Debug, Deserialize)]
struct JsonInput {
    age: i32,
    polyuria: i32,
    polydipsia: i32,
    weakness: i32,
    polyphagia: i32,
    visual_blurring: i32,
    irritability: i32,
    partial_paresis: i32,
    alopecia: i32,
    sudden_weight_loss: i32,
}

#[tokio::main]
async fn main() {
    let a = 10;
    // SERVER RUNNING
    let app = Router::new().layer(CorsLayer::permissive()).route(
        "/",
        post(async move |Json(inp): Json<JsonInput>| -> String {
            let data = vec![
                inp.age as f32,
                inp.polyuria as f32,
                inp.polydipsia as f32,
                inp.weakness as f32,
                inp.polyphagia as f32,
                inp.visual_blurring as f32,
                inp.irritability as f32,
                inp.partial_paresis as f32,
                inp.alopecia as f32,
                inp.sudden_weight_loss as f32,
            ];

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

            let input =
                Tensor::param_from_vector_with_shape(data, &[1, 10], &module_builder, ReqNoGrad)
                    .unwrap();

            let mut module = module_builder.build(model);
            let epoch_builder = EpochBuilder::new(1, input);

            let mut pred = [0., 0.];
            module
                .epoch(epoch_builder, |_, _, model, input|  {
                    let x = model.linear_a.forward(input, ReqNoGrad)?;

                    let x = relu(&x, ReqNoGrad)?;

                    let x = model.linear_b.forward(&x, ReqNoGrad)?;

                    let x = relu(&x, ReqNoGrad)?;

                    let x = model.linear_c.forward(&x, ReqNoGrad)?;
                    let x = relu(&x, ReqNoGrad)?;

                    let x = model.linear_d.forward(&x, ReqNoGrad)?;

                    let soft = softmax(&x, 1, ReqNoGrad)?;

                    let storage = soft.get_storage().borrow();

                    let pred_arr = storage
                        .get_as_array_ref::<Contiguous>(soft.get_array_idx(), ContiguousType::Arr)?
                        .data;
                    pred[0] = pred_arr[0];
                    pred[1] = pred_arr[1];
                    Ok(())
                })
                .unwrap();

            format!("probabilitas prediksi\nbagian kiri negatif diabates awal, bagian kanan positif diabetes awal {:?}\n", pred)
        }),
    );

    let listener = tokio::net::TcpListener::bind("103.87.67.115:3000")
        .await
        .unwrap();
    axum::serve(listener, app).await.unwrap();
}
