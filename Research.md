One of the best resources on the web for comparing Deep Learning structures is [this site](http://rodrigob.github.io/are_we_there_yet/build/classification_datasets_results.html#43494641522d3130)
which is a meticulous curation of academic papers and their benchmarks for various test datasets including the CIFAR-10.

After surveying numerous papers we noticed a trend towards a certain network structure as follows:

1. Input

2. Convolutional Layer

3. Pooling Layer

4. Convolutional Layer

5. Pooling Layer

6. Dense Layer(or other aggregator)

7. Output

There are many variations to this model such as alternating convolutional and pooling layers 3 times instead of 2, or having several dense layers, but this basic structure formed the basis for many of our experiments. The final networks we used for most of our testing is described in the [DL4J challenges page](https://github.com/snakes-in-the-box/see-snake/wiki/DL4J-Usage-Challenges) and in our source code.

It is worth noting that not all sucessfull approaches to this problem use the alternating convolutional-pooling design. Of particular note is [this paper](https://arxiv.org/pdf/1412.6806.pdf) which details an all-convolutional network for use on the CIFAR-10 dataset. During our research a direct copy of this network design was tested but failed to converge on any reasonable accuracy.

The Learning Rate is one of the most important parameters for tuning a neural network. The ideal rate can be many orders of magnitude different for different networks and datasets, and yet ideal values are generally in a narrow range. To allow a network to learn more quickly and to a higher degree of accuracy a learning rate devay policy is frequently implemented. This has the added advantage of taking out some of the guess-work in parameter tuning. [This post](http://machinelearningmastery.com/using-learning-rate-schedules-deep-learning-models-python-keras/) describes in detail some of the more common ways in which learning rate decay is implemented. Documentation on DL4J's Learning Rate Decay Policy can be found [here](http://deeplearning4j.org/doc/org/deeplearning4j/nn/conf/LearningRatePolicy.html). DL4J has 7 decay rate policies to choose from which are described in the above documentation. **Notably missing is the arguments that these 7 policies take or any example of their syntax.** In our research the most common Learning Rate Decay Policy we came across was using large steps down after about 50 to 100 epochs and around 3 decays per experiment. A number of other decay techniques have also used very successfully in the literature.