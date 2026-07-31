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
        public static int Hidden = 12;    //chost 12 for now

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

            //Actual Training Part
            TrainNetwork(200);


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

        static void TrainNetwork(int maxEpochs)
        {
            for (int epoch = 0; epoch < maxEpochs; epoch++)
            {
                double trainSSE = 0;

                foreach (int p in trainIndices)
                {
                    Train(p);

                    // after training on this pattern, measure how wrong the network still is
                    for (int o = 0; o < Outputs; o++)
                    {
                        double error = outputArray[p, o] - outputValues[o]; //actual - new
                        trainSSE += error * error;
                    }
                }

                if (epoch % 10 == 0)
                    Console.WriteLine($"Epoch {epoch}: Train SSE = {trainSSE:F4}");
            }
        }


        static void Train(int p)
        {
            // Step 0: run forward pass first, so hiddenValues[] and outputValues[] are up to date for this bean
            Forward(p);

            // Step 1: compute delta for each OUTPUT neuron
            for (int o = 0; o < Outputs; o++)
            {
                double error = outputArray[p, o] - outputValues[o];      // how wrong were we for this class?
                deltaOutput[o] = error * outputValues[o] * (1 - outputValues[o]);
                // the "* output * (1-output)" part is the sigmoid derivative -
                // it makes bigger corrections when the neuron isn't already saturated near 0 or 1
            }

            // Step 2: compute delta for each HIDDEN neuron
            for (int h = 0; h < Hidden; h++)
            {
                double error = 0;
                for (int o = 0; o < Outputs; o++)
                {
                    // each hidden neuron's error = sum of (output delta * how strongly this hidden neuron feeds that output)
                    error += deltaOutput[o] * weightsHiddenOutput[h, o];
                }
                deltaHidden[h] = error * hiddenValues[h] * (1 - hiddenValues[h]);
                // same sigmoid derivative trick, applied to the hidden neuron's own activation
            }

            // Step 3: update hidden -> output weights, using deltaOutput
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

            // Step 4: update input -> hidden weights, using deltaHidden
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
