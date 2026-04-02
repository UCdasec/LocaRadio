Experiment Plan for Location Authentication Paper 
Prepared by Boyang
For Ryan to read  
Last Modified: 11/20/2025 

Settings: 
 1. Tensorflow, and (potentially integrate it into Vitas AI pipeline to put trained models on FPGAs)

## Experiment 1: Performance of Baseline Models (indoor). 

This experiment evaluates the performance of baseline models (one CNN, please use the baseline CNN/ResNet we used in your TinyRadio paper) on location RF datasets collected from indoor environment (3 feet between a TX and RX, by default). There are always 3 locations/areas. After training, a ML model aims to decide which location it is. 

For each setting (e.g., indoor, 3feet, same RX, same TX), the dataset is saved in three formats, default, filtered, and denoise. All the RF signals are in time-domain. 
- Default is the RF signals received by after applying channel response over raw RF signals. 
- Filtered is the RF signals post-processed after applying channel response, normalization (unknown to Boyang, likely min-max), and Butterworth low filtering. 
- Denoise is the RF signals post-processed after applying channel response, normalization (unknown to Boyang, likely min-max), and DAE filtering

First, train and test the performance of the baseline ResNet with indoor, 3ft, and default data, which can be found below 
Training: Datasets/distance/indoor/Channel_Response/Same_RX_same_TX/Train 
Test: Datasets/distance/indoor/Channel_Response/Same_RX_same_TX/Test 
 
The training data should load all the subfolder data from the ./Train with a bin file from each location.  Note: sliding window needs to apply to the I/Q data in the bin file to extract I/Q frames before passing I/Q frames to a neural network for training or testing. The sliding window approach is the same as what we used for radio fingerprinting. Please use length 864 and stride 864 to extract I/Q frames (same as in TinyRadio).  Please also record the total number of I/Q frames per location/label as it is not clear to Boyang at this point. 

Checkpoint 1: We likely do not need to use all the I/Q frames. If too many, we can randomly select as what we did in TinyRadio. Please let Boyang know that total number of I/Q frames before moving on to the training phase. Also let Boyang know what is the format of the data, FP32 or Int8 (either way is fine, just need to know)? 

When train a ML model, please use the same or similar hyperparameters that we used in TinyRadio.  

Checkpoint 2: once have the initial results on the first model, please share the results and we can discuss before trying other models or datasets. 

Checkpoint 3: Once Checkpoint 2 is passed, then train and test the performance of the baseline ResNet with indoor, 3ft, and filtered data, which can be found below 

Training: Datasets/distance/indoor/Channel_Response/Same_RX_same_TX/Filtered/Train 
Test: Datasets/distance/indoor/Channel_Response/Same_RX_same_Tx/Filtered/Test 

Checkpoint 4: Once Checkpoint 3 is passed, then train and test the performance of the baseline ResNet with indoor, 3ft, and denoised data, which can be found below 

Training: Datasets/distance/indoor/Channel_Response/Same_RX_same_TX/Denoised/Train 
Test: Datasets/distance/indoor/Channel_Response/Same_RX_same_Tx/Denoised/Test 


