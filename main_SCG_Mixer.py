import numpy as np
import keras
from utils import (img_display, get_img_indexes, applyPCA,
                   createImageCubes, save_results_txt, predict_by_batching, get_class_map,
                   AA_andEachClassAccuracy, splitTrainTestSet,
                   loadData)
from sklearn.metrics import cohen_kappa_score, accuracy_score, confusion_matrix
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
import time
import scipy.io as sio

DATASET = "Houston" # Houston, Tangdaowan, Pingan, Qingyun
data, tr, te, class_name = loadData(DATASET)

testRatio = 0.5

    
gt = tr+te
num_classes = gt.max()
_, labels = get_img_indexes(gt, removeZeroindexes = True)

img_display(classes=tr,title='Training',class_name=class_name, Location = "upper left")
img_display(classes=te,title='Testing',class_name=class_name, Location = "upper left")
img_display(classes=gt,title='GT Full',class_name=class_name, Location = "upper left")


###############################################################################
img_display(classes=tr,title='Training Image',class_name=class_name, Location = "upper left")
img_display(classes=te,title='Testing Image',class_name=class_name, Location = "upper left")

train_indexes, train_labels = get_img_indexes(tr, removeZeroindexes = True)
train_indexes, val_indexes, train_labels, val_labels = splitTrainTestSet(train_indexes, train_labels, testRatio = testRatio)

test_indexes, test_labels = get_img_indexes(te, removeZeroindexes = True)
_, labels = get_img_indexes(gt, removeZeroindexes = True)



sample_report = f"{'class': ^25}{'train_num':^10}{'val_num': ^10}{'test_num': ^10}{'total': ^10}\n"
for i in range(1,num_classes+1):
    if i == 0: continue
    sample_report += f"{class_name[i]: ^25}{(train_labels==i-1).sum(): ^10}{(val_labels==i-1).sum(): ^10}{(test_labels==i-1).sum(): ^10}{(gt==i).sum(): ^10}\n"
sample_report += f"{'total': ^25}{len(train_labels): ^10}{len(val_labels): ^10}{len(test_labels): ^10}{len(labels): ^10}"
print(sample_report)

print("Training Percentage =", format(len(train_labels)/len(labels)*100, '.2f'), '%')
print("Validation Percentage =", format(len(val_labels)/len(labels)*100, '.2f'), '%')
print("Testing Percentage =", format(len(test_labels)/len(labels)*100, '.2f'), '%')

###############################################################################
window_size = 9
    
num_PCA = 15

data = applyPCA(data, numComponents = num_PCA, normalization = True)

x_train = createImageCubes(data, train_indexes, windowSize = window_size)
y_train = keras.utils.to_categorical(train_labels)
x_val = createImageCubes(data, val_indexes, windowSize = window_size)
y_val = keras.utils.to_categorical(val_labels)

from model_SCG_Mixer import SCG_Mixer
model = SCG_Mixer(img_list = x_train, num_class = int(num_classes))
model.summary()



Aa = []
Oa = []
K = []
Ea = []
Test_Time = []
for i in range(10):
    print("Iteration number: ",i)
    ##################################################################################

    checkpoint2 = ModelCheckpoint(
        f"Model_Weights/{DATASET}/SCG_Mixer_{i}.weights.h5",
        monitor='val_loss',
        save_best_only=True,
        save_weights_only=True,
        verbose=1
        )
    
    lr_callback = ReduceLROnPlateau(
        monitor='val_accuracy',
        factor=0.5,
        patience=10,
        min_lr=1e-5
        )
    
    # Reset Model Parameters
    model = SCG_Mixer(img_list = x_train, num_class = int(num_classes))

    
    history = model.fit(x_train, y_train,
                        epochs = 5,
                        batch_size = 32,
                        validation_data = (x_val, y_val),
                        callbacks=[checkpoint2, lr_callback],
                        )
    
    
    model.load_weights(f"Model_Weights/{DATASET}/SCG_Mixer_{i}.weights.h5")    
    
    tic = time.perf_counter()
    Y_pred = predict_by_batching(model, input_tensor_idx = test_indexes, 
                                 batch_size = 1000, 
                                 X = data, 
                                 windowSize = window_size)
    toc = time.perf_counter()
    Test_Time.append(toc - tic)
    
    y_pred = np.argmax(Y_pred, axis=1)
    confusion = confusion_matrix(test_labels, y_pred)
    oa = accuracy_score(test_labels, y_pred)
    each_acc, aa = AA_andEachClassAccuracy(confusion)
    kappa = cohen_kappa_score(test_labels, y_pred)
    print("\noa = ", oa) 
    print("aa = ", aa)
    print('Kappa = ', kappa)

   
    Aa.append(float(format((aa)*100, ".2f")))
    Oa.append(float(format((oa)*100, ".2f")))
    K.append(float(format((kappa)*100, ".2f")))
    Ea.append(each_acc*100)
 

print("\n\noa = ", Oa) 
print("aa = ", Aa)
print('Kappa = ', K)
print('\n')
print('Mean OA = ', format(np.mean(Oa), ".2f"), '+', format(np.std(Oa), ".2f"))
print('Mean AA = ', format(np.mean(Aa), ".2f"), '+', format(np.std(Aa), ".2f"))
print('Mean Kappa = ', format(np.mean(K), ".2f"), '+', format(np.std(K), ".2f"))
EA_mean = np.mean(Ea, axis  = 0)
EA_mean = [round(item, 2) for item in EA_mean]
EA_std = np.std(Ea, axis = 0)
EA_std = [round(item, 2) for item in EA_std]


filename = f"txt_results/{DATASET}/SCG_Mixer_results.txt"
save_results_txt(Aa, Oa, K, Ea, class_name, filename, Test_Time)


# Create the class map for the model that is close to the mean OA
i = np.argmin(np.abs(Oa -  np.mean(Oa)))
model.load_weights(f"Model_Weights/{DATASET}/SCG_Mixer_{i}.weights.h5")

Predicted_Class_Map = get_class_map(model, data, gt, window_size)

gt_binary = gt.copy()
gt_binary[gt_binary>0]=1
img_display(classes=Predicted_Class_Map*gt_binary,title='Predicted Class Map',class_name=class_name, Location = "upper left")




Folder = 'Matlab_Outputs/'
Name = "SCG_Mixer"
sio.savemat(Folder + DATASET+'/'+ Name+'.mat', {Name: Predicted_Class_Map})





