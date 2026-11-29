import torch 
import torch.optim as optim
import torch.nn as nn

inputs = torch.tensor([[2.0], [3.0], [4.0], [5.0], [6.0]], dtype=torch.float32)
times = torch.tensor([[11.9], [15.3], [18.8], [22.2], [25.6]], dtype=torch.float32)

model = nn.Sequential(nn.Linear(1,1))
loss_function = nn.MSELoss() # this is the loss function or MSE which is 1/n (n sum i = 1)(miss)^2
optimizer = optim.SGD(model.parameters(), lr=0.01) # Learning rates set how far the weight and bias move on each epoch iteration.

for epoch in range(5000): # epoch is the number of iterations the model will do to learn trough the dataset, in each epoch the model will make a prediction, measure the loss and adjust its params which is (w,b)
    optimizer.zero_grad() # clears the gradients left over for previous epoch
    outputs = model(inputs) # predicted results 
    loss = loss_function(outputs, times) # this is the (predicted outcome - actual value in the dataset)
    loss.backward() # Back Prop this will adjust the weight and bais to get closer to the actual m and c.
    optimizer.step() # responsible for making the adjustments to the params the learning rate will influance by how much the weight and bias are adjusted
    
    if epoch % 10 == 0:
        print(f'epoch {epoch}, loss: {loss.item():.4f}')
    
value = 7.0

with torch.no_grad():
    test_distance = torch.tensor([[value]], dtype=torch.float32)
    predicted_time = model(test_distance)
    print(f'Predicted time for {value} km: {predicted_time.item():.1f} minutes')
