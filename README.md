# Vanishing and Exploding Signals

Group Project of Francisco Pereira, Stavros Dritsas, Eoghan Hayes, Aditya Ashwin Patil

## Repository structure

```
VanishingExplodingSignals/
├── figures/
│   ├── signal_{tanh,relu}.pdf        # activation variance vs depth
│   ├── blame_{tanh,relu}.pdf         # gradient variance vs depth
│   └── phase_{tanh,relu}.pdf         # test accuracy over (c, depth) with trainability boundary
├── notebooks/
│   ├── propagation_results.ipynb     # signal and blame propagation at initialisation
│   └── training_results.ipynb        # analysis of the training experiment
├── results/
│   └── results.json                  # output of the training experiment
├── src/
│   ├── neural_network.py             # NeuralNetwork: customisable neural network interface
│   └── train.py                      # MNIST training loop over activation, depths and gains
├── .gitignore
├── README.md
└── requirements.txt                  # Python dependencies
```

## Usage 

Run the training file from the root folder: `python src/train.py`

## References

- Glorot, X., Bengio, Y. (2010). *Understanding the difficulty of training deep feedforward neural networks.* AISTATS.
- He, K., Zhang, X., Ren, S., Sun, J. (2015). *Delving deep into rectifiers.* ICCV.