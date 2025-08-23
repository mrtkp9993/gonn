package main

import (
	"fmt"

	"github.com/mrtkp9993/gonn/v2/ad"
	"github.com/mrtkp9993/gonn/v2/nn"
)

func main() {
	fmt.Println("=== XOR Problem Example ===")

	// Create a neural network: 2 inputs -> 4 hidden -> 1 output
	layerSizes := []int{2, 4, 1}
	activations := []string{"tanh", "sigmoid"}

	network := nn.NewNeuralNetwork(layerSizes, activations)

	// Print network architecture
	fmt.Println("Network Architecture:")
	network.PrintLayers()
	fmt.Println()

	mse := &nn.MeanSquaredError{}
	trainer := nn.NewTrainer(network, mse, 0.1)

	// XOR training data
	trainingData := [][][]*ad.Variable{
		{
			nn.CreateInputs([]float64{0, 0}),
			nn.CreateTargets([]float64{0}),
		},
		{
			nn.CreateInputs([]float64{0, 1}),
			nn.CreateTargets([]float64{1}),
		},
		{
			nn.CreateInputs([]float64{1, 0}),
			nn.CreateTargets([]float64{1}),
		},
		{
			nn.CreateInputs([]float64{1, 1}),
			nn.CreateTargets([]float64{0}),
		},
	}

	fmt.Println("Training network...")
	losses := trainer.Train(trainingData, 1000)
	fmt.Printf("Final loss: %f\n", losses[len(losses)-1])

	fmt.Println("\nTesting trained network:")
	testInputs := [][]float64{
		{0, 0}, {0, 1}, {1, 0}, {1, 1},
	}

	for _, input := range testInputs {
		predictions := network.Forward(nn.CreateInputs(input))
		fmt.Printf("Input: [%v, %v] -> Output: %.3f\n",
			input[0], input[1], predictions[0].GetData())
	}
}
