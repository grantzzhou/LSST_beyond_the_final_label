[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

The Jupyter Notebook files and code for the proposed models and model training for paper named: <b><i>Beyond the Final Label: Exploiting the Untapped Potential of Classification Histories in Astronomical Light Curve Analysis</i></b> (https://doi.org/10.48550/arXiv.2604.23792).

Purposes and Descriptions for each file:

1. ***lstm_atten_w_flux.ipynb***: model architecture and training for the proposed model that combines a recurrent network and attention mechanisms
2. ***naive_fcn_classifier.ipynb***: model architecture and training for the naive model that directly uses the final classification PMFs for each object as inputs
3. ***model_evaluation_demo.ipynb***: model evaluation with the Early-Stable Classification Metric on baseline classifier A, with test random seed=0;
   for model evaluation on the new classifier, one need to train the model and apply the model on sequentially truncated light curves to obtain the full classification histories
4. ***utils.py***: helper functions for model training and data handling

Due to file size limit, related light curve data can be found at the corresponding Zenodo repository: https://doi.org/10.5281/zenodo.20261776
