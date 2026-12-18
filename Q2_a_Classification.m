clear
clc;
close

data=readmatrix('Classification\dataset-iris.xlsX');

n=size(data,1);
m=size(data,2);

n1=m-1;
n2=50;
n3=30;
n4=20;
n5=1;
rate_train=0.7;

for ii=1:4
    data(:,ii)=data(:,ii)/max(abs(data(:,ii)));
end

data_train=[];
data_test=[];
for i=1:3
    index=find(data(:,n1+1)==i);
    num_train_class=round(numel(index)*rate_train);
    num_test_class=numel(index)-num_train_class;
    data_train=[data_train; data(index(1:num_train_class),:)];%#ok
    data_test=[data_test; data(index(num_train_class+1:end),:)];%#ok
end

eta=0.9;
eta_bias = 0.2;
epoch=100;
a=-1;
b=+1;

num_train=size(data_train,1);
num_test=size(data_test,1);

w1=unifrnd(a,b,[n2 n1]);
w1b=unifrnd(a,b,[1 1]);
o1=zeros(n2,1);
net1=zeros(n2,1);

w2=unifrnd(a,b,[n3 n2]);
w2b=unifrnd(a,b,[1 1]);
o2=zeros(n3,1);
net2=zeros(n3,1);

w3=unifrnd(a,b,[n4 n3]);
w3b=unifrnd(a,b,[1 1]);
o3=zeros(n4,1);
net3=zeros(n4,1);

w4=unifrnd(a,b,[n5 n4]);
w4b=unifrnd(a,b,[1 1]);
o4=zeros(n5,1);
net4=zeros(n5,1);

error_train=zeros(num_train,1);
error_test=zeros(num_test,1);

output_train=zeros(num_train,1);
output_test=zeros(num_test,1);

mse_train=zeros(epoch,1);
mse_test=zeros(epoch,1);

for i=1:epoch
     data_train=data_train(randperm(num_train),:);
    for j=1:num_train
        input=data_train(j,1:n1);
        target=data_train(j,1+n1);
        net1=w1*input' + w1b;
        net2=w2*o1 + w2b;
        net3=w3*o2 + w3b;
        net4=w4*o3 + w4b;

        %%%Relu
%         o1=max(net1, 0);
%         o2=max(net2, 0);
%         o3=max(net3, 0);

        %%%logsig
        o1=logsig(net1);
        o2=logsig(net2);
        o3=logsig(net3);

        %%%tansig
%         o1=tansig(net1);
%         o2=tansig(net2);
%         o3=tansig(net3);

        %%%LeakyRelu
%         o1=max(0.01*net1, net1);
%         o2=max(0.01*net2, net2);
%         o3=max(0.01*net3, net3);

        o4=round(net4);

        error_train(j)=target-o4;
        
        %%%Relu
%         if net1>0
%             A = diag(1);
%         else 
%             A = 0;
%         end
%             
%         if net2>0
%             B = diag(1);
%         else
%             B = 0;
%         end
%             
%         if net3>0
%             C = diag(1);
%         else
%             C = 0;
%         end
% 
%         D = diag(1);


        %%%logsig
        A=diag(o1.*(1-o1));
        B=diag(o2.*(1-o2));
        C=diag(o3.*(1-o3));
        D = diag(1);

        %%%tansig
%         A=diag(1 - o1^2);
%         B=diag(1 - o2^2);
%         C=diag(1 - o3^2);
%         D = diag(1);

        %%%LeakyRelu
%         if net1>0
%             A = diag(1);
%         else 
%             A = diag(0.01);
%         end
%             
%         if net2>0
%             B = diag(1);
%         else
%             B = diag(0.01);
%         end
%             
%         if net3>0
%             C = diag(1);
%         else
%             C = diag(0.01);
%         end
% 
%         D = diag(1);


        w1=w1-eta*error_train(j)*-1*1*(D*w4*C*w3*B*w2*A)'*input;
        w2=w2-eta*error_train(j)*-1*1*(D*w4*C*w3*B)'*o1';
        w3=w3-eta*error_train(j)*-1*1*(D*w4*C)'*o2';
        w4=w4-eta*error_train(j)*-1*1*D*o3';
        w4b = w4b - eta_bias*error_train(j)*-1*1*D*1;
        w3b = w3b - eta_bias*error_train(j)*-1*(D*w4*C)'*1;
        w2b = w2b - eta_bias*error_train(j)*-1*(D*w4*C*w3*B)'*1;
        w1b = w1b - eta_bias*error_train(j)*-1*(D*w4*C*w3*B*w2*A)'*1;
    end
    
    for j=1:num_train
        input=data_train(j,1:n1);
        target=data_train(j,1+n1);
        net1=w1*input' + w1b;
        net2=w2*o1 + w2b;
        net3=w3*o2 + w3b;
        net4=w4*o3 + w4b;

        %%%Relu
%         o1=max(net1, 0);
%         o2=max(net2, 0);
%         o3=max(net3, 0);

        %%%logsig
        o1=logsig(net1);
        o2=logsig(net2);
        o3=logsig(net3);

        %%%tansig
%         o1=tansig(net1);
%         o2=tansig(net2);
%         o3=tansig(net3);

        %%%LeakyRelu
%         o1=max(0.01*net1, net1);
%         o2=max(0.01*net2, net2);
%         o3=max(0.01*net3, net3);
        o4=round(net4);
        output_train(j)=o4;
        error_train(j)=target-o4;
    end
    
    mse_train(i)=mse(error_train);
    
    for j=1:num_test
        input=data_test(j,1:n1);
        target=data_test(j,1+n1);
        net1=w1*input' + w1b;
        net2=w2*o1 + w2b;
        net3=w3*o2 + w3b;
        net4=w4*o3 + w4b;

        %%%Relu
%         o1=max(net1, 0);
%         o2=max(net2, 0);
%         o3=max(net3, 0);

        %%%logsig
        o1=logsig(net1);
        o2=logsig(net2);
        o3=logsig(net3);

        %%%tansig
%         o1=tansig(net1);
%         o2=tansig(net2);
%         o3=tansig(net3);

        %%%LeakyRelu
%         o1=max(0.01*net1, net1);
%         o2=max(0.01*net2, net2);
%         o3=max(0.01*net3, net3);
        o4=round(net4);
        output_test(j)=o4;
        error_test(j)=target-o4;
    end
    
    mse_test(i)=mse(error_test);
    
   
    figure(1);
    subplot(2,2,1),plot(data_train(:,n1+1),'-sr');
    hold on;
    subplot(2,2,1),plot(output_train,'-*b');
    hold off;
    
    subplot(2,2,3),plot(data_test(:,n1+1),'-sr');
    hold on;
    subplot(2,2,3),plot(output_test,'-*b');
    hold off;
    
    subplot(2,2,2),plot(mse_train(1:i),'-r');
    subplot(2,2,4),plot(mse_test(1:i),'-r');
    
end

mse_test = mse_test(epoch)
mse_train = mse_train(epoch)

otuput_test_nn=output_test;
otuput_test_target=data_test(:,n1+1);


number_test1=num_test;
d_t1=zeros(number_test1,2);
d_t2=zeros(number_test1,2);

for i=1:number_test1
    if(otuput_test_target(i)==0)
        d_t1(i,:)=[1 0];
    end
    if(otuput_test_target(i)==1)
        d_t1(i,:)=[0 1];
    end
end

for i=1:number_test1
    if(otuput_test_nn(i)==0)
        d_t2(i,:)=[1 0];
    end
    if(otuput_test_nn(i)==1)
        d_t2(i,:)=[0 1];
    end
end

figure(5);
plotconfusion(d_t1',d_t2');

otuput_train_nn=output_train;
otuput_train_target=data_train(:,n1+1);


number_train=num_train;
d_t1=zeros(number_train,2);
d_t2=zeros(number_train,2);

for i=1:number_train
    if(otuput_train_target(i)==0)
        d_t1(i,:)=[1 0];
    end
    if(otuput_train_target(i)==1)
        d_t1(i,:)=[0 1];
    end
end

for i=1:number_train
    if(otuput_train_nn(i)==0)
        d_t2(i,:)=[1 0];
    end
    if(otuput_train_nn(i)==1)
        d_t2(i,:)=[0 1];
    end
end

figure(6);
plotconfusion(d_t1',d_t2');
