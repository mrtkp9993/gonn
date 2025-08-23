# GoNN - Neural Network Implementation in Go

Basic automatic differentation & neural nets implementation in Go.


## Project Structure

```
gonn/
├── ad/           # Automatic differentiation system
├── nn/           # Neural network implementation
├── examples/     # Standalone example programs
│   ├── xor/      # XOR problem example
│   ├── linear_regression/  # Linear regression example
├── go.mod        # Go module dependencies
└── README.md     # This file
```

## Quick Start

### Running Examples

Each example is available as a standalone program in the `examples/` folder:

```bash
# XOR Problem
go run examples/xor/main.go

# Linear Regression
go run examples/linear_regression/main.go
```

**Available Examples:**
- **XOR Problem**: Training a network to solve the XOR logic gate
- **Linear Regression**: Learning a simple linear function (y = 2x + 1)


## Usage

### Creating a Neural Network

```go
import "muratkoptur.com/gonn/v2/nn"

// Create a network: 2 inputs -> 4 hidden -> 1 output
layerSizes := []int{2, 4, 1}
activations := []string{"tanh", "sigmoid"}
network := nn.NewNeuralNetwork(layerSizes, activations)
```

### Training a Network

```go
import "muratkoptur.com/gonn/v2/ad"

// Create loss function and trainer
mse := &nn.MeanSquaredError{}
trainer := nn.NewTrainer(network, mse, 0.1)

// Prepare training data
trainingData := [][][]*ad.Variable{
    {
        nn.CreateInputs([]float64{0, 0}),
        nn.CreateTargets([]float64{0}),
    },
    {
        nn.CreateInputs([]float64{0, 1}),
        nn.CreateTargets([]float64{1}),
    },
    // ... more training samples
}

// Train the network
losses := trainer.Train(trainingData, 1000)
```

### Making Predictions

```go
// Create input variables
inputs := nn.CreateInputs([]float64{0.5, 0.7})

// Forward pass
predictions := network.Forward(inputs)

// Get prediction value
output := predictions[0].GetData()
```

### Inspecting Network Architecture

```go
// Print detailed information about all layers
network.PrintLayers()

// Get specific information
layers := network.GetLayers()
totalParams := len(network.GetAllParameters())
```


## Testing

Run all tests:

```bash
go test ./...
```

Run specific package tests:

```bash
go test ./ad/...    # Test automatic differentiation
go test ./nn/...    # Test neural networks
```


## License

This project is licensed under the terms specified in the LICENSE file.
