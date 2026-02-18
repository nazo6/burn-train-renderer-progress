use burn::{
    backend::Autodiff,
    data::{
        dataloader::{DataLoaderBuilder, batcher::Batcher},
        dataset::vision::{MnistDataset, MnistItem},
    },
    lr_scheduler::constant::ConstantLr,
    nn::{Linear, LinearConfig, Relu, loss::CrossEntropyLossConfig},
    optim::AdamConfig,
    prelude::*,
    tensor::backend::AutodiffBackend,
};
use burn_train::{
    ClassificationOutput, EvaluatorBuilder, InferenceStep, Learner, SupervisedTraining,
    TrainOutput, TrainStep,
    metric::{AccuracyMetric, LossMetric},
};
use burn_train_renderer_progress::ProgressBarRenderer;

#[derive(Clone, Default)]
pub struct MnistBatcher {}

#[derive(Clone, Debug)]
pub struct MnistBatch<B: Backend> {
    pub images: Tensor<B, 3>,
    pub targets: Tensor<B, 1, Int>,
}

#[derive(Module, Debug)]
pub struct Model<B: Backend> {
    linear1: Linear<B>,
    linear2: Linear<B>,
    linear3: Linear<B>,
    activation: Relu,
}

impl<B: Backend> Model<B> {
    pub fn forward(&self, images: Tensor<B, 3>) -> Tensor<B, 2> {
        let [batch_size, height, width] = images.dims();

        let x = images.reshape([batch_size, height * width]);
        let x = self.linear1.forward(x);
        let x = self.activation.forward(x);
        let x = self.linear2.forward(x);
        let x = self.activation.forward(x);
        self.linear3.forward(x)
    }
}

impl<B: Backend> Model<B> {
    pub fn forward_classification(
        &self,
        images: Tensor<B, 3>,
        targets: Tensor<B, 1, Int>,
    ) -> ClassificationOutput<B> {
        let output = self.forward(images);
        let loss = CrossEntropyLossConfig::new()
            .init(&output.device())
            .forward(output.clone(), targets.clone());

        ClassificationOutput::new(loss, output, targets)
    }
}

impl<B: AutodiffBackend> TrainStep for Model<B> {
    type Input = MnistBatch<B>;
    type Output = ClassificationOutput<B>;

    fn step(&self, batch: MnistBatch<B>) -> TrainOutput<ClassificationOutput<B>> {
        let item = self.forward_classification(batch.images, batch.targets);

        TrainOutput::new(self, item.loss.backward(), item)
    }
}

impl<B: Backend> InferenceStep for Model<B> {
    type Input = MnistBatch<B>;
    type Output = ClassificationOutput<B>;

    fn step(&self, batch: MnistBatch<B>) -> ClassificationOutput<B> {
        self.forward_classification(batch.images, batch.targets)
    }
}

impl<B: Backend> Batcher<B, MnistItem, MnistBatch<B>> for MnistBatcher {
    fn batch(&self, items: Vec<MnistItem>, device: &B::Device) -> MnistBatch<B> {
        let images = items
            .iter()
            .map(|item| TensorData::from(item.image).convert::<B::FloatElem>())
            .map(|data| Tensor::<B, 2>::from_data(data, device))
            .map(|tensor| tensor.reshape([1, 28, 28]))
            // Normalize: scale between [0,1] and make the mean=0 and std=1
            // values mean=0.1307,std=0.3081 are from the PyTorch MNIST example
            // https://github.com/pytorch/examples/blob/54f4572509891883a947411fd7239237dd2a39c3/mnist/main.py#L122
            .map(|tensor| ((tensor / 255) - 0.1307) / 0.3081)
            .collect();

        let targets = items
            .iter()
            .map(|item| {
                Tensor::<B, 1, Int>::from_data([(item.label as i64).elem::<B::IntElem>()], device)
            })
            .collect();

        let images = Tensor::cat(images, 0);
        let targets = Tensor::cat(targets, 0);

        MnistBatch { images, targets }
    }
}

pub fn main() {
    type B = Autodiff<burn::backend::ndarray::NdArray>;
    let device = burn::backend::ndarray::NdArrayDevice::Cpu;

    let model = Model::<B> {
        linear1: LinearConfig::new(28 * 28, 128).init(&device),
        linear2: LinearConfig::new(128, 64).init(&device),
        linear3: LinearConfig::new(64, 10).init(&device),
        activation: Relu,
    };

    let inference_mode: bool = std::env::args().any(|arg| arg == "--inference");

    if !inference_mode {
        let dataloader_train = DataLoaderBuilder::new(MnistBatcher {})
            .batch_size(64)
            .shuffle(42)
            .num_workers(4)
            .build(MnistDataset::train());

        let dataloader_valid = DataLoaderBuilder::new(MnistBatcher {})
            .batch_size(64)
            .shuffle(42)
            .num_workers(4)
            .build(MnistDataset::test());

        let training = SupervisedTraining::new("./artifact", dataloader_train, dataloader_valid)
            .num_epochs(10)
            .metric_train_numeric(AccuracyMetric::new())
            .metric_valid_numeric(AccuracyMetric::new())
            .metric_train_numeric(LossMetric::new())
            .metric_valid_numeric(LossMetric::new())
            .renderer(ProgressBarRenderer::default())
            .with_application_logger(None);

        let _model_trained = training.launch(Learner::new(
            model,
            AdamConfig::new().init(),
            ConstantLr::new(1e-3),
        ));
    } else {
        let evaluator = EvaluatorBuilder::new("./artifact")
            .metric_numeric(AccuracyMetric::new())
            .metric_numeric(LossMetric::new())
            .renderer(Box::new(ProgressBarRenderer::default()))
            .with_application_logger(None)
            .build(model);

        let dataloader_valid = DataLoaderBuilder::new(MnistBatcher {})
            .batch_size(64)
            .num_workers(4)
            .build(MnistDataset::test());
        evaluator.eval("test", dataloader_valid);
    }
}
