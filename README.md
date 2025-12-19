# MFCC

*MFCC feature realization via python*


**Steps**

1. 预加重
2. 分帧、加窗， FFT
3. 计算功率谱
4. 将mel滤波器组应用于功率谱
5. 取所有滤波器组能量的对数
6. DCT去相关处理
