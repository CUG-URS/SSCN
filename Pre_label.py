import ResNet as models
import torch
from torch.autograd import Variable
import os
no_cuda =False
import data_loader
import numpy as np


os.environ["CUDA_VISIBLE_DEVICES"] = "1"
path = '/mnt/data/ws/DSANws/RSSCN77/1'


cuda = not no_cuda and torch.cuda.is_available()
kwargs = {'num_workers': 1, 'pin_memory': True} if cuda else {}

root_path = "/mnt/data/ws/SNRDSANws/"
target_name = "RSSCN77"
batch_size = 1

target_test_loader = data_loader.load_testing(root_path, target_name, batch_size, kwargs)
len_target_dataset = len(target_test_loader.dataset)


model = models.DSAN(num_classes=5)
if cuda:
    model.cuda()
model.load("/mnt/data/ws/SNRDSANws/checkpoints/WHU-RS19-8730.pth")




def test(model):
    model.eval()
    result = []
    s = 400 # 每个类别图片的数量
    sum=0

    #n1, n2=0,0
    s_output_arr=list()
    n1, n2, n3, n4, n5  = 0, 0, 0, 0, 0
    with torch.no_grad():
        for data, target in target_test_loader:
            if cuda:
                data, target = data.cuda(), target.cuda()
            data, target = Variable(data), Variable(target)
            s_output, t_output = model(data, data, target)
            #test_loss += F.nll_loss(F.log_softmax(s_output, dim = 1), target).item() # sum up batch loss
            sig=torch.nn.Softmax()
            s_output_soft=sig(s_output)

            s_output_soft=s_output_soft.cpu()
            s_output_soft=np.array(s_output_soft)
            temp=list()
            for index in range(s_output_soft.shape[1]):
                val=str(s_output_soft[0,index])[:6]
                temp.append(val)
            s_output_txt="    ".join(temp)
            s_output_arr.append(s_output_txt)
            pred = s_output.data.max(1)[1] # get the index of the max log-probability
            #correct += pred.eq(target.data.view_as(pred)).cpu().sum()
            pred = int(pred)
            sum=sum+1
            print(sum)

            if pred == 0:
                n1+=1
            elif pred == 1:
                n2+=1
            elif pred == 2:
                n3+=1
            elif pred == 3:
                n4+=1
            elif pred == 4:
                n5+=1

            result.append(pred)


    Farmland = n1/s    # 计算该类别的预测准确率
    Forest = n2/s
    Parking_lot = n3/s
    Residential = n4/s
    Water = n5/s

    np.savetxt('/mnt/data/ws/SNRDSANws/Results/s_output_results1.txt', s_output_arr, fmt="%s", delimiter=" ")

    return result, Farmland, Forest, Parking_lot, Residential, Water


if __name__ == '__main__':
    a, Farmland, Forest, Parking_lot, Residential, Water = test(model)
    list2 = a


    list = [os.path.join(path,img) for img in os.listdir(path)]
    #print(os.listdir(path))
    list1 = sorted(list,key = lambda x:int(x.split('.')[-2].split('/')[-1].split('_')[-1]))
    #print(list)

    b = []
    for i in range(0,len(list2)):
        b.append(' ----> label:' + str(list2[i]))

    #print(a)

    final_result = []
    for i in range(0,len(list1)):
        final_result.append(list1[i]+str(b[i]))
    print(final_result)
    print(Farmland, Forest, Parking_lot, Residential, Water,end = '   ')
    np.savetxt('/mnt/data/ws/SNRDSANws/Results/final_results1.txt', final_result, fmt="%s", delimiter=" ")

