using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace EVOSAssignment1
{
    internal class Program
    {

        public static int Patterns = 12311; // stuff from the files must be put in here
        public static int Inputs = 16;    // Inputs
        public static int Outputs = 7;     // Outputs

        static double[,] inputArray = new double[Patterns, Inputs]; // inputs put into this array so like in form of 0 to 10 for position 1 for all these inputs
        static double[,] outputArray = new double[Patterns, Outputs]; // one-hot targets of the bean types so only 7 types
        //BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SEKER, SIRA -> possible bean types


        //for storing the min and max of each category
        static double[] featureMin = new double[Inputs];
        static double[] featureMax = new double[Inputs];


        //SPLITTING DATA PHASE:
        static int trainCount;
        static int valCount;
        static int testCount;
            //storage locations of the data i'l put in each category
        static int[] trainIndices;
        static int[] valIndices;
        static int[] testIndices;




        //INITIALIZING THE HIDDEN LAYER (Input and Output)
        public static int Hidden = 8;    //chost 12 for now

        static double[,] weightsInputHidden = new double[Inputs, Hidden];  
        static double[] biasHidden = new double[Hidden];                 

        static double[,] weightsHiddenOutput = new double[Hidden, Outputs]; 
        static double[] biasOutput = new double[Outputs];

        //VALUES FOR THE FEEDFORWARD PART
        static double[] hiddenValues = new double[Hidden];
        static double[] outputValues = new double[Outputs];



        //ACTUAL TRAINING
        static double learningRate = 0.1;

        static double[] deltaOutput = new double[Outputs];
        static double[] deltaHidden = new double[Hidden];


        //Getting to the new stuff in Demo.csv
        public static int DemoPatterns = 50; // number of beans in Demo.csv
        static double[,] demoArray = new double[DemoPatterns, Inputs];
        static string[] classNames = { "DERMASON", "SIRA", "SEKER", "BARBUNYA", "HOROZ", "CALI", "BOMBAY" };



        static void Main(string[] args)
        {
            //reading in the data
            LoadData();
            //getting the minimum and maximum here
            ComputeMinMax();
            //scaling it to be between 1 and 0
            ScaleInputs();
            //shuffling but like it wond be the same ratio's of the different categories, it'll be random.
            SplitData();


            //initializeing the weights for the model
            InitializeWeights();

            //Actual Training Part, stop if dont change for a while
            //TrainNetwork(500, 20);




            //Checking how good the network actually is
            //var (trainSSE, trainAcc) = Evaluate(trainIndices);
            //var (testSSE, testAcc) = Evaluate(testIndices);

            //Console.WriteLine($"\nTrain -> SSE: {trainSSE:F4}, Accuracy: {trainAcc:F2}%");
            //Console.WriteLine($"Test  -> SSE: {testSSE:F4}, Accuracy: {testAcc:F2}%");

            // NEW: try a few configs, log each to the same CSV
            var etaValues = new double[] { 0.05, 0.1, 0.3 };
            var hiddenSizes = new int[] { 6, 8, 12 };

            using (var log = new StreamWriter("training_log.csv"))
            {
                log.WriteLine("Run,Epoch,TrainSSE,ValSSE,ValAcc");

                foreach (var eta in etaValues)
                {
                    foreach (var hSize in hiddenSizes)
                    {
                        Hidden = hSize;
                        learningRate = eta;

                        // resize weight arrays for this hidden size
                        weightsInputHidden = new double[Inputs, Hidden];
                        biasHidden = new double[Hidden];
                        weightsHiddenOutput = new double[Hidden, Outputs];
                        biasOutput = new double[Outputs];
                        hiddenValues = new double[Hidden];
                        deltaHidden = new double[Hidden];

                        InitializeWeights();

                        string runLabel = $"eta{eta}_h{hSize}";
                        TrainNetwork(500, 20, log, runLabel);

                        var (trainSSE, trainAcc) = Evaluate(trainIndices);
                        var (testSSE, testAcc) = Evaluate(testIndices);

                        Console.WriteLine($"[{runLabel}] Train SSE={trainSSE:F4} Acc={trainAcc:F2}% | Test SSE={testSSE:F4} Acc={testAcc:F2}%");
                    }
                }
            }



            // Predicting the 50 unlabeled beans in Demo.csv
            LoadDemoData();
            ScaleDemoData();

            Console.WriteLine("\nDemo.csv predictions:");
            for (int p = 0; p < DemoPatterns; p++)
            {
                ForwardDemo(p);
                int predictedClass = ArgMax(outputValues);
                Console.WriteLine($"Bean {p + 1}: {classNames[predictedClass]}");
            }






            for (int p = 0; p < 3; p++)
            {
                //just reading in the values 
                Console.Write($"Pattern {p}: ");
                for (int i = 0; i < Inputs; i++)
                    Console.Write(inputArray[p, i] + " ");

                //1 where it has that label
                Console.Write(" | Class one-hot: ");
                for (int o = 0; o < Outputs; o++)
                    Console.Write(outputArray[p, o] + " ");

                Console.WriteLine();
                Console.WriteLine();
            }

           
            Console.ReadKey();

        }






        static void LoadDemoData()
        {
            StreamReader br = new StreamReader("Demo.csv");
            br.ReadLine(); 
            string line = br.ReadLine();
            int p = 0;

            while (line != null)
            {
                string[] tokens = line.Split(',');

                for (int i = 0; i < Inputs; i++)
                    demoArray[p, i] = double.Parse(tokens[i]);

                p++;
                line = br.ReadLine();
            }

            br.Close();
        }

        static void ScaleDemoData()
        {
            for (int p = 0; p < DemoPatterns; p++)
            {
                for (int i = 0; i < Inputs; i++)
                {
                    demoArray[p, i] = (demoArray[p, i] - featureMin[i]) / (featureMax[i] - featureMin[i]);
                }
            }
        }

        static void ForwardDemo(int p)
        {
            for (int h = 0; h < Hidden; h++)
            {
                double sum = biasHidden[h];
                for (int i = 0; i < Inputs; i++)
                    sum += demoArray[p, i] * weightsInputHidden[i, h];
                hiddenValues[h] = Sigmoid(sum);
            }

            for (int o = 0; o < Outputs; o++)
            {
                double sum = biasOutput[o];
                for (int h = 0; h < Hidden; h++)
                    sum += hiddenValues[h] * weightsHiddenOutput[h, o];
                outputValues[o] = Sigmoid(sum);
            }
        }


































        static void TrainNetwork(int maxEpochs, int patience, StreamWriter log, string runLabel)
        {
            double bestValSSE = double.MaxValue;
            int epochsSinceImprovement = 0;

            double[,] bestWIH = (double[,])weightsInputHidden.Clone();
            double[] bestBH = (double[])biasHidden.Clone();
            double[,] bestWHO = (double[,])weightsHiddenOutput.Clone();
            double[] bestBO = (double[])biasOutput.Clone();

            for (int epoch = 0; epoch < maxEpochs; epoch++)
            {
                double trainSSE = 0;
                foreach (int p in trainIndices)
                {
                    Train(p);
                    for (int o = 0; o < Outputs; o++)
                    {
                        double error = outputArray[p, o] - outputValues[o];
                        trainSSE += error * error;
                    }
                }

                var (valSSE, valAcc) = Evaluate(valIndices);

                // NEW: write every epoch to the log for plotting
                log.WriteLine($"{runLabel},{epoch},{trainSSE:F4},{valSSE:F4},{valAcc:F2}");

                if (epoch % 10 == 0)
                    Console.WriteLine($"[{runLabel}] Epoch {epoch}: Train SSE = {trainSSE:F4}, Val SSE = {valSSE:F4}, Val Acc = {valAcc:F2}%");

                if (valSSE < bestValSSE)
                {
                    bestValSSE = valSSE;
                    epochsSinceImprovement = 0;
                    bestWIH = (double[,])weightsInputHidden.Clone();
                    bestBH = (double[])biasHidden.Clone();
                    bestWHO = (double[,])weightsHiddenOutput.Clone();
                    bestBO = (double[])biasOutput.Clone();
                }
                else
                {
                    epochsSinceImprovement++;
                    if (epochsSinceImprovement >= patience)
                    {
                        Console.WriteLine($"[{runLabel}] Early stopping at epoch {epoch}");
                        break;
                    }
                }
            }

            weightsInputHidden = bestWIH;
            biasHidden = bestBH;
            weightsHiddenOutput = bestWHO;
            biasOutput = bestBO;
        }














        //says the list where the category is in
        static int ArgMax(double[] arr)
        {
            int best = 0;
            for (int j = 1; j < arr.Length; j++)
            {
                if (arr[j] > arr[best])
                    best = j;
            }
            return best;
        }

        //this says how good the network actually is
        static (double sse, double accuracyPercent) Evaluate(int[] indices)
        {
            double sse = 0;
            int correct = 0;

            foreach (int p in indices)
            {
                Forward(p);//no weight updates

               
                int predictedClass = ArgMax(outputValues);

               
                double[] actualRow = new double[Outputs];
                for (int o = 0; o < Outputs; o++)
                {
                    actualRow[o] = outputArray[p, o];
                    double error = outputArray[p, o] - outputValues[o];
                    sse += error * error;
                }
                int actualClass = ArgMax(actualRow);

                if (predictedClass == actualClass)
                    correct++;
            }

            double accuracyPercent = 100.0 * correct / indices.Length;
            return (sse, accuracyPercent);
        }











      






        static void Train(int p)
        {
           
            Forward(p);

            
            for (int o = 0; o < Outputs; o++)
            {
                double error = outputArray[p, o] - outputValues[o];    
                deltaOutput[o] = error * outputValues[o] * (1 - outputValues[o]);

            }

           
            for (int h = 0; h < Hidden; h++)
            {
                double error = 0;
                for (int o = 0; o < Outputs; o++)
                {
                    
                    error += deltaOutput[o] * weightsHiddenOutput[h, o];
                }
                deltaHidden[h] = error * hiddenValues[h] * (1 - hiddenValues[h]);
               
            }

           
            for (int h = 0; h < Hidden; h++)
            {
                for (int o = 0; o < Outputs; o++)
                {
                    weightsHiddenOutput[h, o] += learningRate * deltaOutput[o] * hiddenValues[h];
                }
            }
            for (int o = 0; o < Outputs; o++)
            {
                biasOutput[o] += learningRate * deltaOutput[o];
            }

           
            for (int i = 0; i < Inputs; i++)
            {
                for (int h = 0; h < Hidden; h++)
                {
                    weightsInputHidden[i, h] += learningRate * deltaHidden[h] * inputArray[p, i];
                }
            }
            for (int h = 0; h < Hidden; h++)
            {
                biasHidden[h] += learningRate * deltaHidden[h];
            }
        }



















        static void Forward(int p)
        {
            //turn the inputs into hidden weights to the 12 hidden
            //input to hidden layer
           
            for (int h = 0; h < Hidden; h++)
            {
                double sum = biasHidden[h];
               

                for(int i=0; i < Inputs; i++)
                {
                    sum += inputArray[p, i] * weightsInputHidden[i, h];
                }

                hiddenValues[h] = Sigmoid(sum); //squash between 0 and 1
            }

            // get the hidden weights to become outputs to the 7 outputs
            //hidden to output layer
            for (int o = 0; o < Outputs; o++)
            {
                double sum = biasOutput[o];
                
                for (int h = 0; h < Hidden; h++)
                {
                    sum += hiddenValues[h] * weightsHiddenOutput[h, o];
                }


                outputValues[o] = Sigmoid(sum);
            }
        }










        //writing in the signoid helper function here
        static double Sigmoid(double x)
        {
            return 1.0 / (1.0 + Math.Exp(-x));
        }



        static void InitializeWeights()
        {
            //Focus:
            //4 things:
            //1.) hidden weights on the input side
            //2.) hidden bias values  for the hidden 12 for now
            //3.) hidden output weight values
            //4.) bias output values for the output values.-> for the 7 in the end

            //start a random thing over here
            Random r = new Random();

            //for over hidden inputs
            for(int i= 0; i < Inputs; i++)
            {
                //focus on the connections here
                for(int h=0; h < Hidden; h++)
                {
                    //will use sigmoid activation function later so like we want values from -0.5 to 0.5
                    weightsInputHidden[i, h] = r.NextDouble() - 0.5;
                }
            }



            for (int h = 0; h < Hidden; h++)
            {
                biasHidden[h] = r.NextDouble() - 0.5;
            }

            for (int h = 0; h < Hidden; h++)
            {
                for (int o = 0; o < Outputs; o++)
                {
                    weightsHiddenOutput[h, o] = r.NextDouble() - 0.5;
                }
            }

         
            for (int o = 0; o < Outputs; o++)
            {
                biasOutput[o] = r.NextDouble() - 0.5;
            }


        }


        static void SplitData()
        {
            // list of 1 to n
            int[] allIndices = new int[Patterns];
            for (int p = 0; p < Patterns; p++)
                allIndices[p] = p;

            // shuffling the list
            Random rng = new Random();
            for (int i = allIndices.Length - 1; i > 0; i--)
            {
                int j = rng.Next(0, i + 1);
                // swaping random and current values
                int temp = allIndices[i];
                allIndices[i] = allIndices[j];
                allIndices[j] = temp;
            }

            // setting the counts
            trainCount = (int)(Patterns * 0.70);
            valCount = (int)(Patterns * 0.15);
            testCount = Patterns - trainCount - valCount;

            // take pieces from the main then put into the array
            trainIndices = allIndices.Take(trainCount).ToArray();
            valIndices = allIndices.Skip(trainCount).Take(valCount).ToArray();
            testIndices = allIndices.Skip(trainCount + valCount).Take(testCount).ToArray();

            Console.WriteLine($"Train: {trainIndices.Length}, Val: {valIndices.Length}, Test: {testIndices.Length}");
        }








        static void ComputeMinMax()
        {



            //maybe helper function for each part? 

            for (int i = 0; i < Inputs; i++)
            {
                //16 inputs right? of like min and max for each right?
                featureMin[i] = inputArray[0, i];
                featureMax[i] = inputArray[0, i];
                //should i not update the 0?

                for (int p = 1; p < Patterns; p++)
                {
                    //min check
                    if(inputArray[p, i] < featureMin[i])
                    {
                        //compare input array to the 

                        featureMin[i] = inputArray[p, i];
                    }

                    //max check
                    if (inputArray[p, i] > featureMax[i])
                    {
                        //
                        featureMax[i] = inputArray[p, i];
                    }


                 
                }

            }
        }

        static void ScaleInputs()
        {
            for (int p = 0; p < Patterns; p++)
            {
                for (int i = 0; i < Inputs; i++)
                {
                    // formula: (value - min) / (max - min)
                    //min max scaling
                    inputArray[p, i] = (inputArray[p, i] - featureMin[i]) / (featureMax[i] - featureMin[i]);
                }
            }
        }

        static void LoadData()
        {
            string[] classNames = { "DERMASON", "SIRA", "SEKER", "BARBUNYA", "HOROZ", "CALI", "BOMBAY" };

            StreamReader br = new StreamReader("BeanData.csv");
            br.ReadLine();
            string line = br.ReadLine();
            int p = 0;

            while (line != null)
            {
                string[] tokens = line.Split(',');

                for (int i = 0; i < Inputs; i++)
                    inputArray[p, i] = double.Parse(tokens[i]);

                string label = tokens[Inputs].Trim();
                int classIndex = Array.IndexOf(classNames, label);
                outputArray[p, classIndex] = 1.0;

                p++;
                line = br.ReadLine();
            }

            br.Close();
        }



    }
}
