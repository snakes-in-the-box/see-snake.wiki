One of the best resources on the web for comparing Deep Learning structures is [this site](http://rodrigob.github.io/are_we_there_yet/build/classification_datasets_results.html#43494641522d3130)
which is a meticulous curation of academic papers and their benchmarks for various test datasets including the CIFAR-10.

After surveying numerous papers we noticed a trend towards a certain network structure as follows:

Input

Convolutional Layer

Pooling Layer

Convolutional Layer

Pooling Layer

Dense Layer(or other aggregator)

Output

There are many variations to this model such as alternating convolutional and pooling layers 3 times instead of 2, or having several dense layers, but this basic structure formed the basis for many of our experiments. The final network we used for most of our testing is exactly described in the [DL4J challenges page](https://github.com/snakes-in-the-box/see-snake/wiki/DL4J-Usage-Challenges)

Particular suggestion for change form 32/64 on first convolutional layers to 96/192 out on 10/9  
https://arxiv.org/pdf/1412.6806.pdf

How to look at decay rates of the learning rate. (Brad)
http://machinelearningmastery.com/using-learning-rate-schedules-deep-learning-models-python-keras/

Documentation on learning Rate Policy
http://deeplearning4j.org/doc/org/deeplearning4j/nn/conf/LearningRatePolicy.html