clear
clc;
close

data=readmatrix('Classification\classification-iris.xlsX');
num_data=size(data,1);

for ii=1:4
    data(:,ii)=data(:,ii)/max(abs(data(:,ii)));
end

n=size(data,1);
m=size(data,2);

n1=m-1;
n2=100;
n3=50;
n4=20;
n5=1;

eta=0.001;
max_epoch=40;
a=-1;
b=+1;

beta1=0.9;
beta2=0.999;
ep=10^-6;
rate_train=0.75;

data_train=[];
data_test=[];

for i=1:3
    index=find(data(:,n1+1)==i);
    num_train_class=round(numel(index)*rate_train);
    num_test_class=numel(index)-num_train_class;
    data_train=[data_train; data(index(1:num_train_class),:)];%#ok
    data_test=[data_test; data(index(num_train_class+1:end),:)];%#ok
end

num_train=size(data_train,1);
num_test=size(data_test,1);

V_w1 = 0;
V_w2 = 0;
V_w3 = 0;  
V_w4 = 0;
V_w1b = 0;
V_w2b = 0;
V_w3b = 0;  
V_w4b = 0;

S_w1 = 0;
S_w2 = 0;
S_w3 = 0;
S_w4 = 0;
S_w1b = 0;
S_w2b = 0;
S_w3b = 0;
S_w4b = 0;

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


mse_train=zeros(max_epoch,1);
mse_test=zeros(max_epoch,1);

for i=1:max_epoch
     data_train=data_train(randperm(num_train),:);
    for j=1:num_train
        input=data_train(j,1:n1);
        target=data_train(j,1+n1);
        net1=w1*input' + w1b;
        net2=w2*o1 + w2b;
        net3=w3*o2 + w3b;
        net4=w4*o3 + w4b;

        %%%Relu
        o1=max(net1, 0);
        o2=max(net2, 0);
        o3=max(net3, 0);

        %%%logsig
%         o1=logsig(net1);
%         o2=logsig(net2);
%         o3=logsig(net3);

        %%%tansig
%         o1=tansig(net1);
%         o2=tansig(net2);
%         o3=tansig(net3);

        %%%LeakyRelu
%         o1=max(0.01*net1, net1);
%         o2=max(0.01*net2, net2);
%         o3=max(0.01*net3, net3);
        net4=w4*o3 + w4b;
%         o4=round(net4);
        o4=net4;

        error_train(j)=target-o4;
        
        %%%Relu
        if net1>0
            A = diag(1);
        else 
            A = 0;
        end
            
        if net2>0
            B = diag(1);
        else
            B = 0;
        end
            
        if net3>0
            C = diag(1);
        else
            C = 0;
        end

        D = diag(1);


        %%%logsig
%         A=diag(o1.*(1-o1));
%         B=diag(o2.*(1-o2));
%         C=diag(o3.*(1-o3));
%         D = diag(1);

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

        % Backward pass to calculate gradients
        dE_dw1 = error_train(j)*-1*1*(D*w4*C*w3*B*w2*A)'*input;   
        dE_dw2 = error_train(j)*-1*1*(D*w4*C*w3*B)'*o1'; 
        dE_dw3 = error_train(j)*-1*1*(D*w4*C)'*o2';
        dE_dw4 = error_train(j)*-1*1*D*o3'; 
        dE_dw4b = error_train(j)*-1*1*D*1;
        dE_dw3b = error_train(j)*-1*(D*w4*C)'*1;
        dE_dw2b = error_train(j)*-1*(D*w4*C*w3*B)'*1;
        dE_dw1b = error_train(j)*-1*(D*w4*C*w3*B*w2*A)'*1;  

        % Update velocity and momentum
        V_w1 = beta1*V_w1 + (1-beta1)*dE_dw1;  
        S_w1 = beta2*S_w1 + (1-beta2)*(dE_dw1).^2;
        V_w1b = beta1*V_w1b + (1-beta1)*dE_dw1b;  
        S_w1b = beta2*S_w1b + (1-beta2)*(dE_dw1b).^2;

        V_w2 = beta1*V_w2 + (1-beta1)*dE_dw2;
        S_w2 = beta2*S_w2 + (1-beta2)*(dE_dw2).^2;   
        V_w2b = beta1*V_w2b + (1-beta1)*dE_dw2b;
        S_w2b = beta2*S_w2b + (1-beta2)*(dE_dw2b).^2;

        V_w3 = beta1*V_w3 + (1-beta1)*dE_dw3;
        S_w3 = beta2*S_w3 + (1-beta2)*(dE_dw3).^2;
        V_w3b = beta1*V_w3b + (1-beta1)*dE_dw3b;
        S_w3b = beta2*S_w3b + (1-beta2)*(dE_dw3b).^2;

        V_w4 = beta1*V_w4 + (1-beta1)*dE_dw4;
        S_w4 = beta2*S_w4 + (1-beta2)*(dE_dw4).^2;        
        V_w4b = beta1*V_w4b + (1-beta1)*dE_dw4b;
        S_w4b = beta2*S_w4b + (1-beta2)*(dE_dw4b).^2;

        % Bias correction 
        V_hat_w1 = V_w1/(1-beta1^j);
        V_hat_w2 = V_w2/(1-beta1^j);
        V_hat_w3 = V_w3/(1-beta1^j); 
        V_hat_w4 = V_w4/(1-beta1^j);
        V_hat_w1b = V_w1b/(1-beta1^j);
        V_hat_w2b = V_w2b/(1-beta1^j);
        V_hat_w3b = V_w3b/(1-beta1^j);
        V_hat_w4b = V_w4b/(1-beta1^j);

        S_hat_w1 = S_w1/(1-beta2^j); 
        S_hat_w2 = S_w2/(1-beta2^j);
        S_hat_w3 = S_w3/(1-beta2^j);
        S_hat_w4 = S_w4/(1-beta2^j);
        S_hat_w1b = S_w1b/(1-beta2^j); 
        S_hat_w2b = S_w2b/(1-beta2^j);
        S_hat_w3b = S_w3b/(1-beta2^j);
        S_hat_w4b = S_w4b/(1-beta2^j);
    
        % Weight updates
        w1 = w1 - (eta ./ sqrt(S_hat_w1) + ep) .* V_hat_w1;   
        w2 = w2 - (eta ./ sqrt(S_hat_w2) + ep) .* V_hat_w2;
        w3 = w3 - (eta ./ sqrt(S_hat_w3) + ep) .* V_hat_w3;
        w4 = w4 - (eta ./ sqrt(S_hat_w4) + ep) .* V_hat_w4; 
        w1b = w1b - (eta ./ sqrt(S_hat_w1b) + ep) .* V_hat_w1b;   
        w2b = w2b - (eta ./ sqrt(S_hat_w2b) + ep) .* V_hat_w2b;
        w3b = w3b - (eta ./ sqrt(S_hat_w3b) + ep) .* V_hat_w3b;
        w4b = w4b - (eta ./ sqrt(S_hat_w4b) + ep) .* V_hat_w4b;
   
    end
    
    for j=1:num_train
        input=data_train(j,1:n1);
        target=data_train(j,1+n1);
        net1=w1*input' + w1b;
        net2=w2*o1 + w2b;
        net3=w3*o2 + w3b;
        net4=w4*o3 + w4b;

        %%%Relu
        o1=max(net1, 0);
        o2=max(net2, 0);
        o3=max(net3, 0);

        %%%logsig
%         o1=logsig(net1);
%         o2=logsig(net2);
%         o3=logsig(net3);

        %%%tansig
%         o1=tansig(net1);
%         o2=tansig(net2);
%         o3=tansig(net3);

        %%%LeakyRelu
%         o1=max(0.01*net1, net1);
%         o2=max(0.01*net2, net2);
%         o3=max(0.01*net3, net3);
        net4=w4*o3 + w4b;
%         o4=round(net4);
        o4=net4;
        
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
        o1=max(net1, 0);
        o2=max(net2, 0);
        o3=max(net3, 0);

        %%%logsig
%         o1=logsig(net1);
%         o2=logsig(net2);
%         o3=logsig(net3);

        %%%tansig
%         o1=tansig(net1);
%         o2=tansig(net2);
%         o3=tansig(net3);

        %%%LeakyRelu
%         o1=max(0.01*net1, net1);
%         o2=max(0.01*net2, net2);
%         o3=max(0.01*net3, net3);
        net4=w4*o3 + w4b;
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

mse_test=max(mse_test)
mse_train=max(mse_train)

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
