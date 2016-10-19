Pipeline Issue:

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



 