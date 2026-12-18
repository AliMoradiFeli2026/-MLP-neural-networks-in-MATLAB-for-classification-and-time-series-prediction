clc
clear
close all

data=readmatrix('Classification\classification-iris.xlsx');
n=size(data,1);
m=size(data,2);

n1=m-1;
n2=30;
n3=15;
n4=10;
n5=1;
rate_train=0.7;
for ii=1:4
    data(:,ii)=data(:,ii)/max(abs(data(:,ii)));
end
data_train=[];
data_validation=[];
for i=1:3
    index=find(data(:,n1+1)==i);
    num_train_class=round(numel(index)*rate_train);
    num_test_class=numel(index)-num_train_class;
    data_train=[data_train; data(index(1:num_train_class),:)];%#ok
    data_validation=[data_validation; data(index(num_train_class+1:end),:)];%#ok
end
num_train=size(data_train,1);
num_validation=size(data_validation,1);

eta=0.01;
eta_bias = 0.01;

epoch=100;
mse_train=zeros(1,epoch);
mse_validation=zeros(1,epoch);

a=-1;
b=1;

w1=unifrnd(a,b,[n2 n1]);
w1b=unifrnd(a,b,[1 1]);
net1=zeros(n2,1);
o1=zeros(n2,1);
pw1=zeros(n2,n1);
pw1b=zeros(1, 1);

w2=unifrnd(a,b,[n3 n2]);
w2b=unifrnd(a,b,[1 1]);
net2=zeros(n3,1);
o2=zeros(n3,1);
pw2=zeros(n3,n2);
pw2b=zeros(1, 1);

w3=unifrnd(a,b,[n4 n3]);
w3b=unifrnd(a,b,[1 1]);
net3=zeros(n4,1);
o3=zeros(n4,1);
pw3=zeros(n4,n3);
pw3b=zeros(1, 1);

w4=unifrnd(a,b,[n5 n4]);
w4b=unifrnd(a,b,[1 1]);
net4=zeros(n5,1);
o4=zeros(n5,1);
pw4=zeros(n5,n4);
pw4b=zeros(1, 1);

w_par=zeros(num_train,n2*n1+n3*n2+n4*n3+n5*n4);
w_parb = zeros(num_train, n2+n3+n4+n5);
I=eye(n2*n1+n3*n2+n4*n3+n5*n4);
Ib = eye(n2+n3+n4+n5);

for i=1:epoch
    error_train=zeros(1,num_train);
    output_train=zeros(1,num_train);
    error=zeros(1,num_train);
    for j=1:num_train
        input=data_train(j,1:n1);
        target=data_train(j,1+n1);
        net1=w1*input' + w1b;
        o1=tansig(net1);
        net2=w2*o1 + w2b;
        o2=tansig(net2);
        net3=w3*o2 + w3b;
        o3=tansig(net3);
        net4=w4*o3 + w4b;
        o4=round(net4);
        error_train(i)=target-o4;

        A=diag(1 - o1.^2);
        B=diag(1 - o2.^2);
        C=diag(1 - o3.^2);
        D =1;

        pw1=1*(D*w4*C*w3*B*w2*A)'*input;
        pw2=-1*(D*w4*C*w3*B)'*o1';
        pw3=-1*(D*w4*C)'*o2';
        pw4=-1*1*D*o3';
        pw4b = -1*D*1;

        pw1b = -1*(D*w4*C*w3*B*w2*A)'*1;
        pw2b = -1*(D*w4*C*w3*B)'*1;
        pw3b = -1*(D*w4*C)'*1;
        
        a=reshape(pw1,numel(pw1),1)';
        b=reshape(pw2,numel(pw2),1)';
        c=reshape(pw3,numel(pw3),1)';
        d=reshape(pw4,numel(pw4),1)';
        e = pw1b';
        f = pw2b';
        g = pw3b';
        h = pw4b';
        w_par(i,:)=[a b c d];
        w_parb(i, :) = [e f g h];
    end
    
    a1=reshape(w1,numel(w1),1)';
    b1=reshape(w2,numel(w2),1)';
    c1=reshape(w3,numel(w3),1)';
    d1=reshape(w4,numel(w4),1)';
    e1 = reshape(w1b, [1, 1])';
    f1 = reshape(w2b, [1, 1])';
    g1 = reshape(w3b, [1, 1])';
    h1 = reshape(w4b, [1, 1])';

    w_par1=[a1 b1 c1 d1];
    w_parb1=[e1*ones(1, n2) f1*ones(1, n3) g1*ones(1, n4) h1*ones(1, n5)];

    miu =100; %error_train * error_train'
    w_par1  = ( w_par1' - inv( w_par' * w_par + miu * I) * w_par' * error_train')';
    w_parb1  = ( w_parb1' - inv( w_parb' * w_parb + miu * Ib) * w_parb' * error_train')';

    a2=w_par1(1:numel(w1));
    b2=w_par1(numel(w1)+1:numel(w1)+numel(w2));
    c2=w_par1(numel(w2)+numel(w1)+1:numel(w2)+numel(w1)+numel(w3));
    d2=w_par1(numel(w3)+numel(w2)+numel(w1)+1:numel(w2)+numel(w1)+numel(w3)+numel(w4));
    e2 = w_parb1(1:n2);
    f2 = w_parb1(n2+1:n3);
    g2 = w_parb1(n3+1:n4);
    h2 = w_parb1(n4+1:n5);

    w1=reshape(a2,n2,n1);
    w2=reshape(b2,n3,n2);
    w3=reshape(c2,n4,n3);
    w4=reshape(d2,n5,n4);



    for j=1:num_train
        input=data_train(j,1:n1);
        target=data_train(j,1+n1);
        net1=w1*input' + w1b;
        o1=tansig(net1);
        net2=w2*o1 + w2b;
        o2=tansig(net2);
        net3=w3*o2 + w3b;
        o3=tansig(net3);
        net4=w4*o3 + w4b;
        o4=round(net4);

        output_train(j)=o4;
        error_train(j)=target-o4;
    end
    mse_train(i)=mse(error_train);
    
    error_test=zeros(1,num_validation);
    output_test=zeros(1,num_validation);
    for j=1:num_validation
        input=data_validation(j,1:n1);
        target=data_validation(j,1+n1);
        net1=w1*input' + w1b;
        o1=tansig(net1);
        net2=w2*o1 + w2b;
        o2=tansig(net2);
        net3=w3*o2 + w3b;
        o3=tansig(net3);
        net4=w4*o3 + w4b;
        o4=round(net4);
        
        output_test(j)=o4;
        error_test(j)=target-o4;
        
    end
    mse_validation(i)=mse(error_test);
    
    figure(1);
    subplot(2,2,1),plot(data_train(:,n1+1),'-sr');
    hold on;
    subplot(2,2,1),plot(output_train,'-*b');
    hold off;
    
    subplot(2,2,3),plot(data_validation(:,n1+1),'-sr');
    hold on;
    subplot(2,2,3),plot(output_test,'-*b');
    hold off;
    
    subplot(2,2,2),plot(mse_train(1:i),'-r');
    subplot(2,2,4),plot(mse_validation(1:i),'-r');
    
end

mse_validation = mse_validation(epoch)
mse_train = mse_train(epoch)

otuput_test_nn=output_test;
otuput_test_target=data_validation(:,n1+1);


number_test1=num_validation;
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

