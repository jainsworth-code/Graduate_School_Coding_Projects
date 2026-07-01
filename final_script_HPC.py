#Name: Justice Ainsworth
#Date: 10-22-2020
#Class: CS 4350-5350 ST:HPC on Embedded Systems 
#Instructor: Gil Gallegos, gil.gallegos@gmail.com
#TA: Christopher Torres, ctorre25@live.nmhu.edu

import cv2
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from time import process_time
np.set_printoptions(suppress=True)

#Random Forest
def random_forest(samples,features,jobs):
    X, y = make_classification(n_samples=samples, n_features=features, n_informative=15, n_redundant=5, random_state=3)
    model = RandomForestClassifier(n_estimators=50, n_jobs=1)
    start = process_time()
    model.fit(X, y)
    end = process_time()
    result = end - start
    return result

#Mass Spring Damper System
def msd_system(number_of_masses,number_of_iterations):
    n = number_of_iterations
    N = number_of_masses
    c = np.zeros((N,1))
    k = np.zeros((N,1))
    M = np.zeros((N,1))
    x_initial = np.zeros((N,1))
    x_dot_initial = np.zeros((N,1))
    x_old = np.zeros((N,1))
    x_dot_old = np.zeros((N,1))
    f = np.zeros((N,1))
    x_dot_new = np.zeros((N,1))
    x_new = np.zeros((N,1))
    x_out = np.zeros((n,N))
    t_out = np.zeros((n,1))

    dt = 0.001
    dk = 0.1
    c[0] = 0.1
    k[0] = 0.1
    M[0] = 0.01

    i=1
    for i in range(N-1):
        c[i] = 0.1
        k[i] = 0.1+dk
        M[i] = 0.1

    c[N-1] = 0.1
    k[N-1] = 0.1
    M[N-1] = 0.1

    x_initial[0] = 0.0
    x_dot_initial[0] = 0.0

    i=1
    for i in range(N-1):

        x_initial[i] = 0.0
        x_dot_initial[i] = 0.0

    x_initial[N-1] = 0.001
    x_dot_initial[N-1] = 0.0

    i=0

    x_old[0] = x_initial[0]
    x_dot_old[0] = x_dot_initial[0]

    i=1
    for i in range(N-1):
        x_old[i]= x_initial[i]
        x_dot_old[i] = x_dot_initial[i]

    x_old[N-1] = x_initial[N-1]
    x_dot_old[N-1] = x_dot_initial[N-1]


    for i in range(n):
        time = process_time()
        f[0] = 1/M[0]*(k[1]*(x_old[1]-x_old[0])+c[1]*(x_dot_old[1]-x_dot_old[0])-k[0]*x_old[0]-c[0]*x_dot_old[0])
        j=1
        for j in range(N-1):
            f[j] = 1/M[j]*(-k[j]*(x_old[j]-x_old[j-1])-c[j]*(x_dot_old[j]-x_dot_old[j-1])+k[j+1]*(x_old[j+1]-x_old[j])+c[j+1]*(x_dot_old[j+1]-x_dot_old[j]))

        f[N-1] = 1/M[N-1]*(-k[N-1]*(x_old[N-1]-x_old[N-2])-c[N-1]*(x_dot_old[N-1]-x_dot_old[N-2]))

        j=0
        for j in range(N):
            x_dot_new[j] = x_dot_old[j] + dt*f[j]

            x_new[j] = x_old[j] + dt*x_dot_old[j]

            x_dot_old[j] = x_dot_new[j]
            x_old[j] = x_new[j]
            x_out[i][j] = x_old[j]

        time2  = process_time()
        t_out[i] = time2 - time

    numpyArr = np.reshape(np.asarray(t_out),(10,10))
    return(numpyArr)

#Coupled SIR
def coupledSIR(number_of_iterations):
    n = number_of_iterations

    b11 = .5
    b12 = b11
    b21 = .25
    b22 = b21
    b31 = .05
    b32 = b31

    k = 1/3

    s1_initial = 1
    i1_initial = 1.27e-6
    r1_initial = 0

    s2_initial = 1
    i2_initial = 1.27e-6
    r2_initial = 0

    s1_old = 0
    s1_new = 0

    i1_old = 0
    i1_new = 0

    r1_old =0
    r1_new =0

    s2_old = 0
    s2_new = 0

    i2_old = 0
    i2_new = 0

    r2_old =0
    r2_new =0

    f_s1 = 0
    f_i1 = 0
    f_r1 = 0

    f_s2 = 0
    f_i2 = 0
    f_r2 = 0

    s1_out = []
    r1_out = []
    i1_out = []

    s2_out = []
    r2_out = []
    i2_out = []

    t_out = []
    dt = 0.001

    time = process_time()

    s1_old = s1_initial
    i1_old = i1_initial
    r1_old = r1_initial

    s2_old = s2_initial
    i2_old = i2_initial
    r2_old = r2_initial

    t_out = []

    for i in range(n):
        f_s1 = -b11*s1_old*i1_old - b12*s1_old*i2_old
        f_i1 = -f_s1 -k*i1_old
        f_r1 = k*i1_old

        f_s2 = -b21*s2_old*i1_old - b22*s2_old*i2_old
        f_i2 = -f_s2 -k*i2_old
        f_r2 = k*i2_old

        s1_new = s1_old +dt*f_s1
        i1_new = i1_old +dt*f_i1
        r1_new = r1_old +dt*f_r1

        s2_new = s2_old +dt*f_s2
        i2_new = i2_old +dt*f_i2
        r2_new = r2_old +dt*f_r2

        s1_old = s1_new
        i1_old = i1_new
        r1_old = r1_new

        s2_old = s2_new
        i2_old = i2_new
        r2_old = r2_new

        time2  = process_time()
        t_out.append(time2 - time)

    numpyArr = np.reshape(np.asarray(t_out),(10,10))

#Mean Process
def meanProcesses(N,functionCall):
    if(functionCall == 0): #REDO!!!!!
        sum_P1 = 0
        for i in range(N):
            result = random_forest(100,20,-1)
            sum_P1 = sum_P1 + result
        mean_P1 = sum_P1 / N
        return(mean_P1)
    elif(functionCall == 1):
        msd_data = msd_system(100,100)
        #return(np.mean(msd_data,axis=1))
        return(msd_data)
    elif(functionCall == 2):
        coupledSIRDat = coupledSIR(100)
        #return(np.mean(coupledSIRDat,axis=1))
        return(coupledSIRDat)
    else:
        print("No function called")

#Scatter Plots
def scatterPlots(meanList1,meanList2,meanList3):
    fig,(ax1,ax2,ax3) = plt.subplots(1,3,figsize = (100,100))
    ax1.set_xlabel('trial no')
    ax1.set_ylabel('time, in seconds')
    ax1.set_title("Random Forest Classifier")

    ax2.set_xlabel('trial no')
    ax2.set_ylabel('time, in seconds')
    ax2.set_title("Mass Damper System")

    ax3.set_xlabel('trial no')
    ax3.set_ylabel('time, in seconds')
    ax3.set_title("SIR Coupled System")

    for i in range(len(meanList1)):
        ax1.plot(meanList1[:,i],'o')
        ax2.plot(meanList2[:,i],'o')
        ax3.plot(meanList3[:,i],'o')

    plt.show()


#Heat Maps
def images(meanList1,meanList2,meanList3):
    max_mean_value_P1 = np.max(meanList1)
    max_mean_value_P2 = np.max(meanList2)
    max_mean_value_P3 = np.max(meanList3)

    norm_P1 = [x / max_mean_value_P1 for x in meanList1]
    norm_P2 = [x / max_mean_value_P2 for x in meanList2]
    norm_P3 = [x / max_mean_value_P3 for x in meanList3]

    scaled_P1 = [x*255 for x in norm_P1]
    scaled_P2 = [x*255 for x in norm_P2]
    scaled_P3 = [x*255 for x in norm_P3]

    type_P1 = np.uint8(scaled_P1)
    type_P2 = np.uint8(scaled_P2)
    type_P3 = np.uint8(scaled_P3)


    shape_P1 = type_P1.reshape((10,10))
    shape_P2 = type_P2.reshape((10,10))
    shape_P3 = type_P3.reshape((10,10))

    img_P1 = Image.fromarray(shape_P1, 'L')
    img_P2 = Image.fromarray(shape_P2, 'L')
    img_P3 = Image.fromarray(shape_P3, 'L')

    img_P1.save('test1.png')
    img_P2.save('test2.png')
    img_P3.save('test3.png')

#############################################################

    img1 = Image.open('test1.png')
    img2 = Image.open('test2.png')
    img3 = Image.open('test3.png')

    plt.figure(figsize=(100,100))
    plt.subplot(1,3,1)
    plt.suptitle('Heat Maps')
    plt.imshow(img1)
    
    plt.subplot(1,3,2)
    plt.imshow(img2)

    plt.subplot(1,3,3)
    plt.imshow(img3)
    plt.show()
    
#############################################################

#standard deviations
def standardDeviationMean(meanList1,meanList2,meanList3):
    std1 = []
    std2 = []
    std3 = []

    mean1 =[]
    mean2 = []
    mean3 = []

    for i in range(len(meanList1)):
        std1.append(np.std(meanList1[:,i]))
        std2.append(np.std(meanList2[:,i]))
        std3.append(np.std(meanList3[:,i]))

        mean1.append(np.mean(meanList1[:,i]))
        mean2.append(np.mean(meanList2[:,i]))
        mean3.append(np.mean(meanList3[:,i]))


    fig, axs = plt.subplots(2,3,figsize = (100,100))

    axs[0, 0].plot(mean1,'r',label ='Random Forest Classifier')
    axs[0, 0].set_title("Mean Random Forest Classifier")
    axs[0, 1].plot(mean2,'g',label ='Mass Damper System')
    axs[0, 1].set_title("Mean Mass Damper System")
    axs[0, 2].plot(mean3,'b',label='SIR Coupled System')
    axs[0, 2].set_title("Mean SIR Coupled System")

    axs[1, 0].plot(std1,'k',label ='Random Forest Classifier')
    axs[1, 0].set_title("STD Random Forest Classifier")
    axs[1, 1].plot(std2,'c',label ='Mass Damper System')
    axs[1, 1].set_title("STD Mass Damper System")
    axs[1, 2].plot(std3,'m',label='Sir Coupled')
    axs[1, 2].set_title("STD Coupled System")
    fig.legend(loc="upper left")
    plt.show()


def runExpirements():
    mean = []
    N_EXP =10
    N_TRI = 10

    for j in range(N_EXP):
        mean.append([])
        for i in range(N_TRI):
            mean[j].append(meanProcesses(5,0))

    msd_data = meanProcesses(5,1)
    coupledSIRData = meanProcesses(5,1)
    random_forest = np.array((mean))
    return(random_forest,msd_data,coupledSIRData)



def helperMain():
    random_forest,msd_data,coupledSIRData = runExpirements()
    scatterPlots(random_forest,msd_data,coupledSIRData)
    images(random_forest,msd_data,coupledSIRData)
    standardDeviationMean(random_forest,msd_data,coupledSIRData)

if __name__ == "__main__":
    helperMain()
