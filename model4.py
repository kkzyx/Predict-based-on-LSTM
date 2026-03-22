import pandas as pd
import mplfinance as mpf

def LSTM(file):
    df=file
    print(type(df))
    df.index=pd.to_datetime(df.date)#索引转为日期
    #df = df.iloc[::-1]#由于获取的数据是倒序的，需要将其调整为正序
    #mpf.plot(df[-50:],type='candle')#绘制最近50天的数据

    dataX = []  # 属性
    dataY = []  # 标签
    k = 0
    tempX = []  # 储存某个历史200天数据
    tempY = []  # 储存某个未来7天数据
    for index, rows in df.iterrows():
        if k < 200:
            k += 1
            tempX.append([rows['open'], rows['close'], rows['high'], rows['low']])
            continue
        if k < 207:
            k += 1
            tempY.append([rows['open'], rows['close'], rows['high'], rows['low']])
            continue
        dataX.append(tempX[:])
        dataY.append(tempY[:])

        tempX = tempX[1:] + tempY[:1]

        tempY = tempY[1:]
        tempY.append([rows['open'], rows['close'], rows['high'], rows['low']])
    dataX.append(tempX[:])  # 加上最后一项
    dataY.append(tempY[:])  # 加上最后一项

    import torch
    import torch.utils.data as Data

    dataX = torch.tensor(dataX)  # 列表转Tensor
    dataY = torch.tensor(dataY)  # 列表转Tensor

    dataset = Data.TensorDataset(dataX, dataY)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])  # 以8:2比例划分训练集和测试集

    train_loader = Data.DataLoader(
        dataset=train_dataset,
        batch_size=64,
        shuffle=True
    )
    test_loader = Data.DataLoader(
        dataset=test_dataset,
        batch_size=64,
        shuffle=True
    )

    from torch.nn import LSTM,Module,Linear
    class MyModel(Module):
        def __init__(self):
            super(MyModel,self).__init__()
            self.lstm=LSTM(input_size=4,hidden_size=4,num_layers=2,batch_first=True)
            self.linear=Linear(800,28)#将结果映射到7天的数据
        def forward(self,x):
            return self.linear(self.lstm(x)[0].reshape(-1,800))


    import torch.nn.functional as F

    model = MyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    lossList = []  # 记录训练loss
    lossListTest = []  # 记录测试loss
    for epoch in range(100):
        loss_nowEpoch = []
        model.train()
        for step, (batch_x, batch_y) in enumerate(train_loader):
            out = model(batch_x)  # 模型输入
            Loss = F.mse_loss(out, batch_y.view(-1, 28))  # loss计算，将batch_y从(64,7,4)变形为(64,28)
            optimizer.zero_grad()  # 当前batch的梯度不会再用到，所以清除梯度
            Loss.backward()  # 反向传播计算梯度
            optimizer.step()  # 更新参数
            loss_nowEpoch.append(Loss.item())
            break
        lossList.append(sum(loss_nowEpoch) / len(loss_nowEpoch))

        loss_nowEpochTest = []
        model.eval()
        for step, (batch_x, batch_y) in enumerate(test_loader):
            out = model(batch_x)
            Loss = F.mse_loss(out, batch_y.view(-1, 28))  # 将batch_y从(64,7,4)变形为(64,28)
            loss_nowEpochTest.append(Loss.item())
            break
        lossListTest.append(sum(loss_nowEpochTest) / len(loss_nowEpochTest))

        print(">>> EPOCH{} averTrainLoss:{:.3f} averTestLoss:{:.3f}".format(epoch + 1, lossList[-1], lossListTest[-1]))

    import matplotlib.pyplot as plt
    """
    plt.plot(list(range(200)), lossList, label='Train')
    plt.plot(list(range(200)), lossListTest, label='Test')
    plt.legend()
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.show()
    """
    X=torch.tensor(df[['open','close','high','low']][-200:].to_numpy())
    Y=model(X.view(1,200,4).float()).reshape(7,4)
    result=pd.DataFrame(torch.vstack((X,Y)).detach().numpy())
    """result.index=list(df.index[-200:])+[pd.Timestamp('2022-07-12 00:00:00'),pd.Timestamp('2022-07-13 00:00:00'),
                                  pd.Timestamp('2022-07-14 00:00:00'),pd.Timestamp('2022-07-15 00:00:00'),
                                  pd.Timestamp('2022-07-18 00:00:00'),pd.Timestamp('2022-07-19 00:00:00'),
                                  pd.Timestamp('2022-07-20 00:00:00')]"""
    result.columns=['open','close','high','low']
    #mpf.plot(result[-21:],type='candle')
    print(type(result))
    print(result.head())
    result.to_csv('rusult_out.csv')

    return result

