ML Project - Object Classification" 
Name:Rudrakshi Gupta

 I have built an image classifier that can identify 4 objects — bottle, pen, book and mango. I took 87 photos myself using my iPhone and trained a CNN (Convolutional Neural Network) using PyTorch. The goal was to understand how different settings like learning rate, batch size, dropout and optimiser affect how well the model learns.I originally wanted to use TensorFlow but it does not support Python 3.14 which is the version I have. So I used PyTorch instead which worked perfectly and is also more popular for research and learning.

I took the images on different background, lightings and positions. I then transferred the images to my laptop using AirDrop.My iPhone saves photos in HEIC format by default which PyTorch couldn't read, so I had to convert all images to JPG format using a terminal command called sips. I took 24 photos of a bottle, 20 photos of a pen, 22 photos of a book, 21 photos of a mango, so in total of 87 images.I split the dataset into 80% for training (69 images) and 20% for validation (18 images). The model trains on the training set and is tested on the validation set which it has never seen before.I chose these 4 objects because they are very different from each other in shape and colour, which makes it easier for the model to learn to tell them apart.	

A CNN(Convolutional Neural Network)is a type of neural network which is designed specifically for images.It looks for images likes edges , shapes and colour. My model consists of 2 convolutional layers.The first convolutional layer looks for simple patterns like edges and lines.The second convolutional layer combines those simple patterns to find more complex shapes like "round shape = bottle cap" or "rectangular = book" These layers detect pattern in the images.After each convolutional layer there is Maxpooling layer which shrinks the image size and keeps only the important information. This also makes the model faster and less likely to overfit. After the convolutional layers the image is still a 2D grid of numbers.Flattening converts it into a single long list of numbers.This is needed because the next layers only work with lists not grids.First fully connected layer (128 neuron) — combines all the patterns found by convolutional layers.Second fully connected layer (4 neurons) — one neuron for each class (bottle, pen, book, mango). Whichever neuron has the highest value = that's the model's prediction.The model uses ReLU activation to help it learn faster, Dropout 0.3 to prevent overfitting, Adam optimizer with learning rate 0.001, images resized to 64x64 pixels, batch size 32 and trained for 20 epochs.

Experiment 1:Optimizer
I changed the optimiser from adam to SGD. Adam optimiser automatically adjusts its learning rate to each weight.SGD is a simple optimiser. It takes the same fixed step size.Learning rate of 0.001 is too small a step for SGD, so it barely learns almost nothing in 20 epochs.
Adam: Final train acc:100%            SGD:Final train acc:30%
      Final val acc:89%                   Final val acc:22%

Experiment 2:Learning rate
I kept Adam optimizer and changed only the learning rate. I tried 3 different values — 0.0001, 0.001 and 0.01.
When lr=0.0001, the model learned very slowly.Train accuracy was still only 94% at epoch 20, still improving but ran out of time. 
When lr=0.001, it works best and reached a train accuracy of 100% and 89% val accuracy. 
When lr=0.01, the model was running too fast and overshooting. At epoch 7 the loss was 0.07 and then it jumps to 0.503.At epoch 13 loss was 7.681, which is a huge spike.Val loss is between 0.341 and 3.746. This is called instability, which means that the learning rate is too high and the model keeps overshooting and can't settle. 

Experiment 3:Batch size
The batch size originally is 32. When we change it to 8 the train accuracy remains 100% and val accuracy decreases from 89% to 83%. With small batch size the model updates weights more frequently but each update is based on fewer images so it's noisier. Like making decision based on less information each one. When I changed batch size to 64, the final val accuracy stayed at 89% but the train accuracy decreases to 99%, same as the baseline. The model learned a bit slower in the early epochs but reached the same result. Batch size 32 was the sweet spot for this dataset — small enough to update frequently but large enough to make reliable updates.

Experiment 4:Dropout
Dropout randomly switches off a percentage of neurons during training to stop the model from memorising the training data.I tried 3 different dropout values — 0.0 (no dropout), 0.3 (baseline) and 0.5.
Dropout 0.0 — no neurons switched off, model memorized training data more, train loss went all the way down to 0.002 but val accuracy was still 89%
Dropout 0.3 — worked well, val accuracy 89%
Dropout 0.5 — too aggressive, val loss kept increasing from 0.341 to 2.139 even though val accuracy stayed at 89%
When dropout 0.0, the model memorises too much and cannot analyse new images properly. When dropout 0.5, too many neurons switched off and the  model struggles to learn.Dropout 0.3 is a sweet spot for this dataset.At higher dropout the model randomly switches off some neurons and so it is harder to learn. Without dropout the model is overfit but on this small dataset it didn't hurt val accuracy much. 

Experiment 5:Epochs 
Epoch is complete pass through your dataset. I originally trained for 20 epochs.Then when I changed it to 50 epochs the train accuracy remained 100% while the final val accuracy decreases from 89% to 83%. More training actually made it worse. Looking at the pattern:
Epoch 9: val loss=0.424(best point)
Epoch 43-44:val accuracy hit 94% briefly 
Epoch 50: val loss=0.803, back down to 83% 
This is overfitting, the model memorising the training images so much that it failed to genaralise to new images. So more epochs don't always mean better results.

Experiment 6:Regularisation 
Regularisation penalizes large weights to prevent overfitting.L2 regularisation is a technique to prevent overfitting. I added weight_decay=0.01 to the Adam optimizer. This is how PyTorch applies L2 regularization.Val accuracy stayed the same at 89%,but training was more stable. Train accuracy didn't hit 100% as aggressively and val loss stayed more consistent throughout training.L2 regularization didn't improve accuracy on this small dataset but it made training more stable. It stopped the model from becoming too confident on training data.Like dropout, L2 regularization is more useful on larger datasets where overfitting is a bigger problem.

During my experiments, two experiments completely failed or became unstable.
Failure 1 - SGD learning rate=0.001
The accuracy was stuck at 22% the whole time, and the model barely learned anything.This experiment failed because SGD needs a bigger learning rate than Adam. Learning rate of 0.001 was too small for SGD so it took tiny steps and couldn't learn in 20 epochs.

Failure 2 - Adam learning rate=0.01
The loss was jumping all over the place and the val accuracy was only 67%. It failed becauselearning rate was too high and the model kept overshooting the right answer and couldn't settle down.

In this project I learned about what an epoch is, difference between train and val accuracy.I came to know about different optimisers like Adam and SGD. I learned how to change HEIC images to png and the importance of learning rate. I  learned how to build and train a CNN from scratch using PyTorch.I also saw the application of overfitting while making changes in the code. 

The thing that surprised me was when I increased the number of epochs from 20 to 50, I was expecting the val accuracy to increase but turns out it didn't.The val accuracy actually decreased.

At first I was confused when PyTorch couldn't read my photos. I didn't know what HEIC format was or why it was a problem. After researching I found out that iPhone saves photos in HEIC format by default and PyTorch only supports JPG and PNG. I fixed this by converting all images using a terminal command called sips.

If I had to do something differently I would have added more classes and more images in the dataset so that the model analyses better.I would also try early stopping so the model automatically stops training when val accuracy starts dropping instead of running for a fixed number of epochs.

