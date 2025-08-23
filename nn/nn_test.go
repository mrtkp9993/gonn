package nn

import (
	"fmt"
	"testing"

	"github.com/mrtkp9993/gonn/v2/ad"
	"github.com/stretchr/testify/assert"
)

var tol = 1e-5

func TestNewNeuron(t *testing.T) {
	neuron := NewNeuron(3, "sigmoid")

	assert.Equal(t, 3, len(neuron.GetWeights()))
	assert.Equal(t, "sigmoid", neuron.GetActivation())
	assert.NotNil(t, neuron.GetBias())
	assert.NotEmpty(t, neuron.GetName())
}

func TestNeuronForward(t *testing.T) {
	neuron := NewNeuron(2, "identity")

	neuron.GetWeights()[0].SetData(0.5)
	neuron.GetWeights()[1].SetData(0.3)
	neuron.GetBias().SetData(0.1)

	inputs := []*ad.Variable{
		ad.NewVariable(1.0, nil, "input1"),
		ad.NewVariable(2.0, nil, "input2"),
	}

	output := neuron.Forward(inputs)

	expected := 1.2
	assert.InDelta(t, expected, output.GetData(), tol)
}

func TestNeuronActivationFunctions(t *testing.T) {
	neuron := NewNeuron(1, "sigmoid")
	neuron.GetWeights()[0].SetData(1.0)
	neuron.GetBias().SetData(0.0)

	inputs := []*ad.Variable{ad.NewVariable(0.0, nil, "input")}

	output := neuron.Forward(inputs)

	expected := 0.5
	assert.InDelta(t, expected, output.GetData(), tol)
}

func TestNewLayer(t *testing.T) {
	layer := NewLayer(3, 2, "relu")

	assert.Equal(t, 3, len(layer.GetNeurons()))
	assert.Equal(t, 2, len(layer.GetNeurons()[0].GetWeights()))
	assert.Equal(t, "relu", layer.GetNeurons()[0].GetActivation())
	assert.NotEmpty(t, layer.GetName())
}

func TestLayerForward(t *testing.T) {
	layer := NewLayer(2, 2, "identity")

	layer.GetNeurons()[0].GetWeights()[0].SetData(1.0)
	layer.GetNeurons()[0].GetWeights()[1].SetData(0.0)
	layer.GetNeurons()[0].GetBias().SetData(0.0)

	layer.GetNeurons()[1].GetWeights()[0].SetData(0.0)
	layer.GetNeurons()[1].GetWeights()[1].SetData(1.0)
	layer.GetNeurons()[1].GetBias().SetData(0.0)

	inputs := []*ad.Variable{
		ad.NewVariable(2.0, nil, "input1"),
		ad.NewVariable(3.0, nil, "input2"),
	}

	outputs := layer.Forward(inputs)

	assert.Equal(t, 2, len(outputs))
	assert.InDelta(t, 2.0, outputs[0].GetData(), tol)
	assert.InDelta(t, 3.0, outputs[1].GetData(), tol)
}

func TestNewNeuralNetwork(t *testing.T) {
	layerSizes := []int{2, 3, 1}
	activations := []string{"relu", "sigmoid"}

	nn := NewNeuralNetwork(layerSizes, activations)

	assert.Equal(t, 2, len(nn.GetLayers()))
	assert.Equal(t, 3, len(nn.GetLayers()[0].GetNeurons()))
	assert.Equal(t, 1, len(nn.GetLayers()[1].GetNeurons()))
	assert.Equal(t, "relu", nn.GetLayers()[0].GetNeurons()[0].GetActivation())
	assert.Equal(t, "sigmoid", nn.GetLayers()[1].GetNeurons()[0].GetActivation())
}

func TestNeuralNetworkForward(t *testing.T) {
	layerSizes := []int{2, 2, 1}
	activations := []string{"identity", "identity"}

	nn := NewNeuralNetwork(layerSizes, activations)

	nn.GetLayers()[0].GetNeurons()[0].GetWeights()[0].SetData(1.0)
	nn.GetLayers()[0].GetNeurons()[0].GetWeights()[1].SetData(0.0)
	nn.GetLayers()[0].GetNeurons()[0].GetBias().SetData(0.0)

	nn.GetLayers()[0].GetNeurons()[1].GetWeights()[0].SetData(0.0)
	nn.GetLayers()[0].GetNeurons()[1].GetWeights()[1].SetData(1.0)
	nn.GetLayers()[0].GetNeurons()[1].GetBias().SetData(0.0)

	nn.GetLayers()[1].GetNeurons()[0].GetWeights()[0].SetData(1.0)
	nn.GetLayers()[1].GetNeurons()[0].GetWeights()[1].SetData(1.0)
	nn.GetLayers()[1].GetNeurons()[0].GetBias().SetData(0.0)

	inputs := []*ad.Variable{
		ad.NewVariable(1.0, nil, "input1"),
		ad.NewVariable(2.0, nil, "input2"),
	}

	outputs := nn.Forward(inputs)

	assert.Equal(t, 1, len(outputs))
	expected := 3.0
	assert.InDelta(t, expected, outputs[0].GetData(), tol)
}

func TestMeanSquaredError(t *testing.T) {
	mse := &MeanSquaredError{}

	predictions := []*ad.Variable{
		ad.NewVariable(1.0, nil, "pred1"),
		ad.NewVariable(2.0, nil, "pred2"),
	}

	targets := []*ad.Variable{
		ad.NewVariable(0.0, nil, "target1"),
		ad.NewVariable(3.0, nil, "target2"),
	}

	loss := mse.Compute(predictions, targets)

	expected := 1.0
	assert.InDelta(t, expected, loss.GetData(), tol)
}

func TestTrainerTrainStep(t *testing.T) {
	layerSizes := []int{1, 1}
	activations := []string{"identity"}

	nn := NewNeuralNetwork(layerSizes, activations)

	nn.GetLayers()[0].GetNeurons()[0].GetWeights()[0].SetData(0.5)
	nn.GetLayers()[0].GetNeurons()[0].GetBias().SetData(0.0)

	mse := &MeanSquaredError{}
	trainer := NewTrainer(nn, mse, 0.1)

	inputs := []*ad.Variable{ad.NewVariable(1.0, nil, "input")}
	targets := []*ad.Variable{ad.NewVariable(2.0, nil, "target")}

	initialLoss := trainer.TrainStep(inputs, targets)

	assert.True(t, initialLoss > 0)

	newWeight := nn.GetLayers()[0].GetNeurons()[0].GetWeights()[0].GetData()
	assert.NotEqual(t, 0.5, newWeight)
}

func TestNeuralNetworkParameters(t *testing.T) {
	layerSizes := []int{2, 3, 1}
	activations := []string{"relu", "sigmoid"}

	nn := NewNeuralNetwork(layerSizes, activations)

	params := nn.GetAllParameters()
	expectedParams := 13
	assert.Equal(t, expectedParams, len(params))
}

func TestPrintLayers(t *testing.T) {
	layerSizes := []int{2, 4, 3, 1}
	activations := []string{"relu", "tanh", "sigmoid"}

	nn := NewNeuralNetwork(layerSizes, activations)

	assert.NotPanics(t, func() {
		nn.PrintLayers()
	})
}

func TestResetGradients(t *testing.T) {
	layerSizes := []int{1, 1}
	activations := []string{"identity"}

	nn := NewNeuralNetwork(layerSizes, activations)

	nn.GetLayers()[0].GetNeurons()[0].GetWeights()[0].SetGrad(0.5)
	nn.GetLayers()[0].GetNeurons()[0].GetBias().SetGrad(0.3)

	nn.ResetGradients()

	assert.Equal(t, 0.0, nn.GetLayers()[0].GetNeurons()[0].GetWeights()[0].GetGrad())
	assert.Equal(t, 0.0, nn.GetLayers()[0].GetNeurons()[0].GetBias().GetGrad())
}

func TestUpdateParameters(t *testing.T) {
	layerSizes := []int{1, 1}
	activations := []string{"identity"}

	nn := NewNeuralNetwork(layerSizes, activations)

	initialWeight := 0.5
	initialBias := 0.1
	weightGrad := 0.2
	biasGrad := 0.1
	learningRate := 0.1

	nn.GetLayers()[0].GetNeurons()[0].GetWeights()[0].SetData(initialWeight)
	nn.GetLayers()[0].GetNeurons()[0].GetBias().SetData(initialBias)
	nn.GetLayers()[0].GetNeurons()[0].GetWeights()[0].SetGrad(weightGrad)
	nn.GetLayers()[0].GetNeurons()[0].GetBias().SetGrad(biasGrad)

	nn.UpdateParameters(learningRate)

	expectedWeight := initialWeight - learningRate*weightGrad
	expectedBias := initialBias - learningRate*biasGrad

	assert.InDelta(t, expectedWeight, nn.GetLayers()[0].GetNeurons()[0].GetWeights()[0].GetData(), tol)
	assert.InDelta(t, expectedBias, nn.GetLayers()[0].GetNeurons()[0].GetBias().GetData(), tol)
}

func TestCreateInputsAndTargets(t *testing.T) {
	values := []float64{1.0, 2.0, 3.0}

	inputs := CreateInputs(values)
	targets := CreateTargets(values)

	assert.Equal(t, len(values), len(inputs))
	assert.Equal(t, len(values), len(targets))

	for i, val := range values {
		assert.InDelta(t, val, inputs[i].GetData(), tol)
		assert.InDelta(t, val, targets[i].GetData(), tol)
	}
}

func TestXORProblem(t *testing.T) {
	layerSizes := []int{2, 4, 1}
	activations := []string{"tanh", "sigmoid"}

	nn := NewNeuralNetwork(layerSizes, activations)
	mse := &MeanSquaredError{}
	trainer := NewTrainer(nn, mse, 0.1)
	// XOR training data
	trainingData := [][][]*ad.Variable{
		{
			CreateInputs([]float64{0, 0}),
			CreateTargets([]float64{0}),
		},
		{
			CreateInputs([]float64{0, 1}),
			CreateTargets([]float64{1}),
		},
		{
			CreateInputs([]float64{1, 0}),
			CreateTargets([]float64{1}),
		},
		{
			CreateInputs([]float64{1, 1}),
			CreateTargets([]float64{0}),
		},
	}

	trainer.learningRate = 0.05
	losses := trainer.Train(trainingData, 2000)

	assert.True(t, losses[len(losses)-1] < losses[0])

	inputs := CreateInputs([]float64{0, 1})
	predictions := nn.Forward(inputs)

	assert.True(t, predictions[0].GetData() > 0.3)
}

func TestBackwardPass(t *testing.T) {
	layerSizes := []int{1, 1}
	activations := []string{"identity"}

	nn := NewNeuralNetwork(layerSizes, activations)

	nn.GetLayers()[0].GetNeurons()[0].GetWeights()[0].SetData(0.3)
	nn.GetLayers()[0].GetNeurons()[0].GetBias().SetData(0.1)

	inputs := []*ad.Variable{ad.NewVariable(2.0, nil, "input")}
	targets := []*ad.Variable{ad.NewVariable(1.0, nil, "target")}

	predictions := nn.Forward(inputs)

	fmt.Printf("Input: %f\n", inputs[0].GetData())
	fmt.Printf("Weight: %f\n", nn.GetLayers()[0].GetNeurons()[0].GetWeights()[0].GetData())
	fmt.Printf("Bias: %f\n", nn.GetLayers()[0].GetNeurons()[0].GetBias().GetData())
	fmt.Printf("Prediction: %f\n", predictions[0].GetData())
	fmt.Printf("Target: %f\n", targets[0].GetData())

	mse := &MeanSquaredError{}
	loss := mse.Compute(predictions, targets)

	loss.Backward()

	weightGrad := nn.GetLayers()[0].GetNeurons()[0].GetWeights()[0].GetGrad()
	biasGrad := nn.GetLayers()[0].GetNeurons()[0].GetBias().GetGrad()

	fmt.Printf("Loss: %f\n", loss.GetData())
	fmt.Printf("Weight grad: %f\n", weightGrad)
	fmt.Printf("Bias grad: %f\n", biasGrad)

	assert.NotEqual(t, 0.0, weightGrad)
	assert.NotEqual(t, 0.0, biasGrad)
}
