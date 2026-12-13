# Vanishing and Exploding Signals

Investigation into the problem of vanishing and exploding signals and gradients in fully-connected deep neural networks.

## Repository structure

```
VanishingExplodingSignals/
├── figures/
│   ├── blame_relu.pdf                # gradient variance vs depth for ReLU
│   ├── blame_tanh.pdf                # gradient variance vs depth for tanh
│   ├── phase_lr0.001_epochs.pdf      # test accuracy over (c, depth)
│   ├── settle_tanh.pdf               # settled values for tanh
│   ├── signal_relu.pdf               # signal variance vs depth for ReLU
│   └── signal_tanh.pdf               # signal variance vs depth for tanh
├── notebooks/
│   ├── propagation_results.ipynb     # signal and blame propagation at initialisation
│   └── training_results.ipynb        # analysis of the training experiment
├── results/
│   └── results.json                  # compiled output of the training experiment
├── src/
│   ├── neural_network.py             # NeuralNetwork: customisable neural network interface
│   └── train.py                      # MNIST training loop over grids
├── .gitignore
├── README.md
└── requirements.txt                  # Python dependencies
```

## Recreating Results 

To run the training file from the root folder with a specified seed: `python -m src.train --seed 0`

## Authors

Francisco Pereira, Eoghan Hayes, Stavros Dritsas, Aditya Ashwin Patil

## Use of AI Tools

We used Claude (Opus~5.5, Anthropic) to assist with formatting of docstrings for our code and to help with the creation of some of the plots that we present. 

## References

- Glorot, X., Bengio, Y. (2010). *Understanding the difficulty of training deep feedforward neural networks.* AISTATS.
- He, K., Zhang, X., Ren, S., Sun, J. (2015). *Delving deep into rectifiers.* ICCV.