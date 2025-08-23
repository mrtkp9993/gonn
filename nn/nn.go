package nn

import (
	"fmt"
	"math"
	"math/rand"

	"github.com/mrtkp9993/gonn/v2/ad"
)

var identifier int64 = 1

type Layer struct {
	neurons []*Neuron
	name    string
}

// NewLayer creates a new layer with specified number of neurons and inputs
func NewLayer(numNeurons, numInputs int, activation string) *Layer {
	neurons := make([]*Neuron, numNeurons)
	for i := 0; i < numNeurons; i++ {
		neurons[i] = NewNeuron(numInputs, activation)
	}

	identifier++
	return &Layer{
		neurons: neurons,
		name:    fmt.Sprintf("layer_%d", identifier),
	}
}

// Forward performs forward pass through the layer
func (l *Layer) Forward(inputs []*ad.Variable) []*ad.Variable {
	outputs := make([]*ad.Variable, len(l.neurons))
	for i, neuron := range l.neurons {
		outputs[i] = neuron.Forward(inputs)
	}
	return outputs
}

func (l *Layer) GetNeurons() []*Neuron {
	return l.neurons
}

func (l *Layer) GetName() string {
	return l.name
}

type Neuron struct {
	weights    []*ad.Variable
	bias       *ad.Variable
	activation string
	name       string
}

// NewNeuron creates a new neuron with random weights and bias
func NewNeuron(numInputs int, activation string) *Neuron {
	weights := make([]*ad.Variable, numInputs)
	for i := 0; i < numInputs; i++ {
		// Xavier/Glorot initialization
		weight := (rand.Float64() - 0.5) * 2 * math.Sqrt(6.0/float64(numInputs))
		weights[i] = ad.NewVariable(weight, nil, "weight")
	}

	bias := ad.NewVariable((rand.Float64()-0.5)*0.1, nil, "bias")

	identifier++
	return &Neuron{
		weights:    weights,
		bias:       bias,
		activation: activation,
		name:       fmt.Sprintf("neuron_%d", identifier),
	}
}

// Forward performs forward pass through the neuron
func (n *Neuron) Forward(inputs []*ad.Variable) *ad.Variable {
	if len(inputs) != len(n.weights) {
		panic(fmt.Sprintf("Expected %d inputs, got %d", len(n.weights), len(inputs)))
	}

	sum := n.bias
	for i, input := range inputs {
		sum = sum.Add(n.weights[i].Mul(input))
	}

	return n.applyActivation(sum)
}

func (n *Neuron) applyActivation(x *ad.Variable) *ad.Variable {
	switch n.activation {
	case "identity":
		return x.Identity()
	case "sigmoid":
		return x.Sigmoid()
	case "tanh":
		return x.Tanh()
	case "relu":
		return x.ReLU()
	case "leaky_relu":
		return x.LeakyReLU(0.1)
	default:
		return x.Identity()
	}
}

func (n *Neuron) GetWeights() []*ad.Variable {
	return n.weights
}

func (n *Neuron) GetBias() *ad.Variable {
	return n.bias
}

func (n *Neuron) GetActivation() string {
	return n.activation
}

func (n *Neuron) GetName() string {
	return n.name
}

type NeuralNetwork struct {
	layers []*Layer
	name   string
}

// NewNeuralNetwork creates a new neural network with specified architecture
func NewNeuralNetwork(layerSizes []int, activations []string) *NeuralNetwork {
	if len(layerSizes) < 2 {
		panic("Neural network must have at least input and output layers")
	}

	if len(activations) != len(layerSizes)-1 {
		panic("Number of activations must match number of layers (excluding input)")
	}

	layers := make([]*Layer, len(layerSizes)-1)
	for i := 0; i < len(layerSizes)-1; i++ {
		layers[i] = NewLayer(layerSizes[i+1], layerSizes[i], activations[i])
	}

	identifier++
	return &NeuralNetwork{
		layers: layers,
		name:   fmt.Sprintf("nn_%d", identifier),
	}
}

// Forward performs forward pass through the entire network
func (nn *NeuralNetwork) Forward(inputs []*ad.Variable) []*ad.Variable {
	current := inputs
	for _, layer := range nn.layers {
		current = layer.Forward(current)
	}
	return current
}

func (nn *NeuralNetwork) GetLayers() []*Layer {
	return nn.layers
}

func (nn *NeuralNetwork) GetName() string {
	return nn.name
}

func (nn *NeuralNetwork) PrintLayers() {
	fmt.Printf("Neural Network: %s\n", nn.name)
	fmt.Printf("Total layers: %d\n", len(nn.layers))
	fmt.Println("Layer details:")

	for i, layer := range nn.layers {
		fmt.Printf("  Layer %d (%s):\n", i+1, layer.GetName())
		fmt.Printf("    Neurons: %d\n", len(layer.GetNeurons()))
		fmt.Printf("    Inputs per neuron: %d\n", len(layer.GetNeurons()[0].GetWeights()))
		fmt.Printf("    Activation: %s\n", layer.GetNeurons()[0].GetActivation())
		fmt.Printf("    Parameters: %d weights + %d biases = %d total\n",
			len(layer.GetNeurons())*len(layer.GetNeurons()[0].GetWeights()),
			len(layer.GetNeurons()),
			len(layer.GetNeurons())*(len(layer.GetNeurons()[0].GetWeights())+1))
		fmt.Println()
	}

	totalParams := len(nn.GetAllParameters())
	fmt.Printf("Total network parameters: %d\n", totalParams)
}

func (nn *NeuralNetwork) GetAllParameters() []*ad.Variable {
	var params []*ad.Variable

	for _, layer := range nn.layers {
		for _, neuron := range layer.GetNeurons() {
			params = append(params, neuron.GetWeights()...)
			params = append(params, neuron.GetBias())
		}
	}

	return params
}

func (nn *NeuralNetwork) ResetGradients() {
	for _, layer := range nn.layers {
		for _, neuron := range layer.GetNeurons() {
			for _, weight := range neuron.GetWeights() {
				weight.SetGrad(0)
			}
			neuron.GetBias().SetGrad(0)
		}
	}
}

func (nn *NeuralNetwork) UpdateParameters(learningRate float64) {
	for _, layer := range nn.layers {
		for _, neuron := range layer.GetNeurons() {
			for _, weight := range neuron.GetWeights() {
				newWeight := weight.GetData() - learningRate*weight.GetGrad()
				weight.SetData(newWeight)
			}

			bias := neuron.GetBias()
			newBias := bias.GetData() - learningRate*bias.GetGrad()
			bias.SetData(newBias)
		}
	}
}

type LossFunction interface {
	Compute(predictions, targets []*ad.Variable) *ad.Variable
}

type MeanSquaredError struct{}

func (mse *MeanSquaredError) Compute(predictions, targets []*ad.Variable) *ad.Variable {
	if len(predictions) != len(targets) {
		panic("Predictions and targets must have same length")
	}

	var sum *ad.Variable
	for i, pred := range predictions {
		diff := pred.Sub(targets[i])
		squared := diff.Pow(2)
		if sum == nil {
			sum = squared
		} else {
			sum = sum.Add(squared)
		}
	}

	return sum.Div(ad.NewVariable(float64(len(predictions)), nil, "n"))
}

type Trainer struct {
	network      *NeuralNetwork
	lossFunc     LossFunction
	learningRate float64
}

func NewTrainer(network *NeuralNetwork, lossFunc LossFunction, learningRate float64) *Trainer {
	return &Trainer{
		network:      network,
		lossFunc:     lossFunc,
		learningRate: learningRate,
	}
}

func (t *Trainer) TrainStep(inputs, targets []*ad.Variable) float64 {
	t.network.ResetGradients()
	predictions := t.network.Forward(inputs)
	loss := t.lossFunc.Compute(predictions, targets)
	loss.Backward()
	t.network.UpdateParameters(t.learningRate)
	return loss.GetData()
}

func (t *Trainer) Train(trainingData [][][]*ad.Variable, epochs int) []float64 {
	losses := make([]float64, epochs)

	for epoch := 0; epoch < epochs; epoch++ {
		totalLoss := 0.0

		for _, sample := range trainingData {
			if len(sample) != 2 {
				panic("Each training sample must have inputs and targets")
			}

			inputs := sample[0]
			targets := sample[1]

			loss := t.TrainStep(inputs, targets)
			totalLoss += loss
		}

		avgLoss := totalLoss / float64(len(trainingData))
		losses[epoch] = avgLoss

		if epoch%100 == 0 {
			fmt.Printf("Epoch %d, Average Loss: %f\n", epoch, avgLoss)
		}
	}

	return losses
}

func CreateInputs(values []float64) []*ad.Variable {
	inputs := make([]*ad.Variable, len(values))
	for i, val := range values {
		inputs[i] = ad.NewVariable(val, nil, "input")
	}
	return inputs
}

func CreateTargets(values []float64) []*ad.Variable {
	targets := make([]*ad.Variable, len(values))
	for i, val := range values {
		targets[i] = ad.NewVariable(val, nil, "target")
	}
	return targets
}
