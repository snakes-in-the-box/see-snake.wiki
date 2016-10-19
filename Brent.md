# Pipeline Issue:

Our data was organized in the following structure: There was a directory 'train' that contained all of our training data, which held sub-directories named for each of the categories (airplane, automobile etc.) containing the images associated with each category. We need our image pipeline to be able to read in all of the images, identify their features, vectorize the image, and label them according to the category directory they were in. 

The method to do so based on the example provided by DeepLearning4J was as follows:

    def pipeline(path:String):(DataSetIterator,DataSetIterator) =
        try {
        val parentDir: File = new File(path)
        val filesInDir: FileSplit = new FileSplit(parentDir, allowedExtensions, randNumGen)
        val labelMaker: ParentPathLabelGenerator = new ParentPathLabelGenerator()
        val pathFilter: BalancedPathFilter = new BalancedPathFilter(randNumGen, allowedExtensions, labelMaker)
        val filesInDirSplit: Array[InputSplit] = filesInDir.sample(pathFilter, 90, 10)
        val trainData: InputSplit = filesInDirSplit(0)
        val testData: InputSplit = filesInDirSplit(1)
        val recordTest: ImageRecordReader = new ImageRecordReader(height, width, channels, labelMaker)
        val recordTrain: ImageRecordReader = new ImageRecordReader(height, width, channels, labelMaker)
        recordTest.initialize(testData)
        recordTrain.initialize(trainData)
        val dataTest: DataSetIterator = new RecordReaderDataSetIterator(recordTest, 10, 1, outputNum)
        val dataTrain: DataSetIterator = new RecordReaderDataSetIterator(recordTrain, 10, 1, outputNum)
        (dataTrain, dataTest)
    }   catch {
        case ex:Exception => println(ex.toString)
        System.exit(-1)
        return null
        }
    }

This pipeline was able to read in the images as needed, and returned a 90-10 split of the data to be used as training and testing sets respectively. In order to have the pipeline return the entire training set as a single data set we modified the code as follows:

    def pipeline(path:String):DataSetIterator =
        try {
            val parentDir: File = new File(path)
            val filesInDir: FileSplit = new FileSplit(parentDir, allowedExtensions)
            val labelMaker: ParentPathLabelGenerator = new ParentPathLabelGenerator()
            val pathFilter: BalancedPathFilter = new BalancedPathFilter(randNumGen, allowedExtensions, labelMaker)
            val filesInDirSplit: Array[InputSplit] = filesInDir.sample(pathFilter, 100, 0)
            val record: ImageRecordReader = new ImageRecordReader(height, width, channels, labelMaker)
            record.initialize(filesInDirSplit(0))
            val data: DataSetIterator = new RecordReaderDataSetIterator(record, 10, 1, outputNum)
            data
    }   catch {
            case ex:Exception => println(ex.toString)
            System.exit(-1)
            return null
        }
    }

Some explanation as to the reasoning behind our method is required. The reason we still created an InputSplit array (filesInDirSplit) even though we were doing a '100-0' split (meaning it wasn't actually subdividing the data) was in order to allow us to use the BalancedPathFilter (pathFilter) in the .sample() method. What the BalancedPathFilter does, is to randomize the paths of the images being processed, and to organize the data in suck a way that each mini-batch used for training would have equal numbers of each category. This equal distribution of the training data was needed for optimal network training.

So now that we had a method that read in our training data per the requirements stated above, we needed to be able to do the same with a separate set of testing data, organized in the same manner; herein lies the issue. Because we were using the BalancedPathFilter to organize our training data, there was no way to deterministically assign the image categories to their numeric value used by the neural network. To clarify, the way the pipeline represents the classification of each image is by a vector of size[# of categories], with each index of the vector corresponding to a category, (e.g. cat -> 0, airplane -> 1, etc.) with a 1 at any index representing the image is a member of the corresponding category and a 0 representing it is not. Where this becomes an issue is, due to the nature of the operation of BalancedPathFilter, the ordering of the categories in it's mini-batches varied from run to run (though obviously within a single run they were the same for all mini-batches of the data set). As in, in some executions of the pipeline cat may have been defined as index 0 and dog as index 1 etc. but in other cases airplane was defined as index 0, frog was index 1 etc. The issue this created is that when using the pipeline to read in out training data, we would then run the trained network on a separate set of testing data, our network appeared to have an accuracy _worse_ than random, because the numerical values of the categories it trained on, were different than the numerical values of the categories in the testing set.

Now, there does at first glance appear to be a simple solution to this issue, which is to just not use BalancedPathFilter, thus the labels with always be numbered in alphabetical order. _However,_ doing so would have abandoned the balanced training which we desired as the neural net would first train entirely on airplanes then automobiles then birds etc. which would significantly lower the accuracy of our network. So we needed to be able to still use BalancedPathFilter, but in such a way as to match the numeric values of the training and testing set categories. There we a number of varied novel attempts to modify the pipeline in order to solve this issue, the triviality and fruitlessness of which make them not worth going into detail on here. The important point is, after thorough research into the operation of and the examination of the source code of every single class used in the pipeline, we determined it was not possible to use BalancedPathFilter and still enable our pipeline and network to function as we needed them to. 

We do have some suggestions for the remedy of this issue. Firstly, we would like to acknowledge the possibility of there already existing some technique for accomplishing our needs that we were not aware of, _however_ as stated we thoroughly read through all of DeepLearning4J's tutorials, documentation, and source code regarding all aspects our pipeline, so if such a technique existed it was neither evident nor intuitive (see the section on Technical Documentation issues). As for suggested solutions they are as follows:

1. Add to the BalancedPathFilter class in either the constructor or as a method the ability for the user to explicitly define the category label vector in the order they will correspond to the numeric classification vector. This should be possible since after the creation of the first mini-batch, the BalancedPathFilter itself has already defined the categories ordering as in subsequent mini-batches they are all identical, therefore explicitly defining the categories before the first mini-batch should not interfere with its operation.

2. Should #1 not prove possible, instead allow a remapping of categorical numeric values to be done by the MultiLayerNetwork (or other such similar) class. There are a multitude of ways this could be accomplished. One such way is have the model has been trained using .fit(), either inherently or by a method call from the user, it stores the string array of labels from the data set (it assumes they are in their corresponding numeric order). Then, when a user calls either predict or output on their testing set, there would be an overloaded version of the method that allows them to pass in a string array of the labels for their testing data in whatever order they may be in, and the network would then create a map of its indexes to the indexes of the testing labels, allowing for it to output the correct predicted category numeric values as expected by the user. This technique would add a negligible amount of space and time to the operation of the network, and is only one of many ways this solution could be implemented.

# Convolutional Network Configuration Issue

As we were doing image processing, we decided to use a convolutional network as our neural net structure. The example code for creating and configuring a convolutional neural net as provided by the DeepLearning4J website is as follows (it has since been modified it seems but this is how we saw it when we were working on the project):

    MultiLayerConfiguration.Builder builder = new NeuralNetConfiguration.Builder()
        .seed(seed)
        .iterations(iterations)
         .regularization(true).l2(0.0005)
         .learningRate(.01)
         .learningRateDecayPolicy(LearningRatePolicy.Inverse).lrPolicyDecayRate(0.001).lrPolicyPower(0.75)
         .weightInit(WeightInit.XAVIER)
         .optimizationAlgo(OptimizationAlgorithm.STOCHASTIC_GRADIENT_DESCENT)
         .updater(Updater.NESTEROVS).momentum(0.9)
         .list()
         .layer(0, new ConvolutionLayer.Builder(5, 5)
             .nIn(nChannels)
             .stride(1, 1)
             .nOut(20)
             .activation("identity")
             .build())
         .layer(1, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
             .kernelSize(2,2)
             .stride(2,2)
             .build())
         .layer(2, new ConvolutionLayer.Builder(5, 5)
             .stride(1, 1)
             .nOut(50)
             .activation("identity")
             .build())
         .layer(3, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
             .kernelSize(2,2)
             .stride(2,2)
             .build())
             .layer(4, new DenseLayer.Builder().activation("relu")
             .nOut(500).build())
         .layer(5, new OutputLayer.Builder(LossFunctions.LossFunction.NEGATIVELOGLIKELIHOOD)
             .nOut(outputNum)
             .activation("softmax")
             .build())
         .backprop(true).pretrain(false);

         new ConvolutionLayerSetup(builder, 28, 28, 3)
         MultiLayerConfiguration conf = builder.build();
         MultiLayerNetwork model = new MultiLayerNetwork(conf);
         model.init();

Our modified version for use on our data was:

    val builder: MultiLayerConfiguration.Builder = new NeuralNetConfiguration.Builder()
       .seed(seed)
       .iterations(iterations)
       .regularization(true).l2(0.0005)
       .learningRate(learnRate)
       .weightInit(WeightInit.XAVIER)
       .optimizationAlgo(OptimizationAlgorithm.STOCHASTIC_GRADIENT_DESCENT)
       .updater(Updater.NESTEROVS).momentum(0.5)
       .list()
       .layer(0, new ConvolutionLayer.Builder(3, 3)
           .nIn(nChannels)
           .stride(1, 1)
           .padding(1,1)
           .nOut(32)
           .activation("relu")
           .dropOut(dropOutRetainProbability)
           .build())
       .layer(1, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
           .kernelSize(2, 2)
           .stride(2, 2)
           .build())
       .layer(2, new ConvolutionLayer.Builder(3, 3)
           .stride(1, 1)
           .padding(1,1)
           .nOut(64)
           .activation("relu")
           .dropOut(dropOutRetainProbability)
           .build())
       .layer(3, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
           .kernelSize(2, 2)
           .stride(2, 2)
           .build())
       .layer(4, new ConvolutionLayer.Builder(3, 3)
           .stride(1,1)
           .padding(1,1)
           .nOut(128)
           .activation("relu")
           .dropOut(dropOutRetainProbability)
           .build())
       .layer(5, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
           .kernelSize(2, 2)
           .stride(2, 2)
           .build())
       .layer(6, new DenseLayer.Builder().activation("relu")
           .nOut(1024)
           .dropOut(dropOutRetainProbability).build())
       .layer(7, new DenseLayer.Builder().activation("relu")
           .nOut(512)
           .dropOut(dropOutRetainProbability).build())
       .layer(8, new OutputLayer.Builder(LossFunctions.LossFunction.NEGATIVELOGLIKELIHOOD)
           .nOut(outputNum)
           .activation("softmax")
           .build())
       .backprop(true).pretrain(false)

    new ConvolutionLayerSetup(builder, 32, 32, 3)

    val conf: MultiLayerConfiguration = builder.build()

    val model: MultiLayerNetwork = new MultiLayerNetwork(conf)
    model.init()
 
After creating this configuration and running multiple tests in which it functioned properly we noticed that ConvolutionLayerSetup was deprecated, so of course we resolved to change our network so that it were up to date with that latest methods (this being what is now in the tutorial though that is beside the point as the deprecation was not the issue as will be explained). 

It was _after_ we removed the deprecated object and instead used the .setInputType(InputType.convolutionalFlat(32,32,3)) method as specified in the most up-to-date version of DL4J as our method of configuring our network that the issue arose. The issue being that whenever we attempted to execute our program with the network using filter sizes of 3,3 we received this compile time error:

    [error] (run-main-0) java.lang.IllegalStateException: Invalid input configuration (layer name = "null") for height: inHeight=15, kernelH=2, padH=0, strideH=2; (15-2+2*0)/2 is not an integer
    java.lang.IllegalStateException: Invalid input configuration (layer name = "null") for height: inHeight=15, kernelH=2, padH=0, strideH=2; (15-2+2*0)/2 is not an integer
        at org.deeplearning4j.nn.conf.layers.InputTypeUtil.getOutputTypeCnnLayers(InputTypeUtil.java:45)
        at org.deeplearning4j.nn.conf.layers.SubsamplingLayer.getOutputType(SubsamplingLayer.java:85)
        at org.deeplearning4j.nn.conf.MultiLayerConfiguration$Builder.build(MultiLayerConfiguration.java:432)
        at org.deeplearning4j.nn.conf.NeuralNetConfiguration$ListBuilder.build(NeuralNetConfiguration.java:223)
        at SeeSnake.Driver$.main(Driver.scala:118)
        at SeeSnake.Driver.main(Driver.scala)
        at sun.reflect.NativeMethodAccessorImpl.invoke0(Native Method)
        at sun.reflect.NativeMethodAccessorImpl.invoke(NativeMethodAccessorImpl.java:62)
        at sun.reflect.DelegatingMethodAccessorImpl.invoke(DelegatingMethodAccessorImpl.java:43)
        at java.lang.reflect.Method.invoke(Method.java:497)
    [trace] Stack trace suppressed: run last compile:run for the full output.
    java.lang.RuntimeException: Nonzero exit code: 1
        at scala.sys.package$.error(package.scala:27)
    [trace] Stack trace suppressed: run last compile:run for the full output.
    [error] (compile:run) Nonzero exit code: 1
    [error] Total time: 8 s, completed Oct 8, 2016 7:26:41 PM

When we were using the deprecated method for configuring the network we did not receive this error. Neither after updating the configuration to the newest method when we used a filter size of 5,5 did we receive the error. It was only when trying to use our desired filter size of 3,3 with newest configuration did this error occur. We did our best to find the source of the error and how we could remedy it, but there was nothing we were able to change to allow our filter size of 3,3 to work with the newest configuration. So we were forced to return to using the deprecated method of configuration for our network.

As for suggested solutions to this issue, as it is some very specific case that occurs in the inner-workings of the .setInputType(InputType.convolutionalFlat(32,32,3)) method, we were never able to identify the specific source of the problem other than that it is the most recent configuration method that causes it. The only solution we had was to use the deprecated method, but this is clearly an issue since a method that has been deprecated should by definition neven be needed, but at the moment it is actually more stable than the new method.