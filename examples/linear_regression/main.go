package main

import (
	"fmt"
	"math/rand/v2"

	"github.com/mrtkp9993/gonn/v2/ad"
	"github.com/mrtkp9993/gonn/v2/nn"
)

func main() {
	fmt.Println("=== Linear Regression Example ===")

	// Create a simple network: 1 input -> 1 output (no hidden layers)
	layerSizes := []int{1, 1}
	activations := []string{"identity"}

	network := nn.NewNeuralNetwork(layerSizes, activations)
	mse := &nn.MeanSquaredError{}
	trainer := nn.NewTrainer(network, mse, 0.01)

	var trainingData [][][]*ad.Variable
	for i := 0; i < 100; i++ {
		x := float64(i) / 10.0
		y := 2*x + 1 + rand.Float64()*0.5

		trainingData = append(trainingData, [][]*ad.Variable{
			nn.CreateInputs([]float64{x}),
			nn.CreateTargets([]float64{y}),
		})
	}

	fmt.Println("Training linear regression network...")
	losses := trainer.Train(trainingData, 500)
	fmt.Printf("Final loss: %f\n", losses[len(losses)-1])

	// Test the trained network
	fmt.Println("\nTesting trained network:")
	testX := []float64{0.5, 1.0, 2.0, 5.0}
	for _, x := range testX {
		predictions := network.Forward(nn.CreateInputs([]float64{x}))
		expected := 2*x + 1
		fmt.Printf("Input: %.1f -> Predicted: %.3f, Expected: %.3f\n",
			x, predictions[0].GetData(), expected)
	}
}
