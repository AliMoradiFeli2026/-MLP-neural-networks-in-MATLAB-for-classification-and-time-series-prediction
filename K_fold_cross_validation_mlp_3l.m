clear
clc;
close

data = xlsread('classification-iris.xlsX');

n = size(data, 1);
m = size(data, 2);

n1 = m - 1;
n2 = 30;
n3 = 20;
n4 = 1;

eta = 0.02;
max_epoch = 10;
a = -1;
b = +1;

rate_train = 0.7;

k = 5; % Number of folds

% Initialize variables to store performance metrics
mse_train = zeros(k, 1);
mse_test = zeros(k, 1);

for fold = 1:k
    % Split data into training and testing sets for the current fold
    cv = cvpartition(size(data, 1), 'KFold', k);
    training_indices = training(cv, fold);
    testing_indices = test(cv, fold);
    
    data_train = data(training_indices, :);
    data_test = data(testing_indices, :);
    
    num_train = size(data_train, 1);
    num_test = size(data_test, 1);
    
    w1 = unifrnd(a, b, [n2 n1]);
    o1 = zeros(n2, 1);
    net1 = zeros(n2, 1);

    w2 = unifrnd(a, b, [n3 n2]);
    o2 = zeros(n3, 1);
    net2 = zeros(n3, 1);

    w3 = unifrnd(a, b, [n4 n3]);
    o3 = zeros(n4, 1);
    net3 = zeros(n4, 1);

    error_train = zeros(num_train, 1);
    error_test = zeros(num_test, 1);

    output_train = zeros(num_train, 1);
    output_test = zeros(num_test, 1);

    % Training loop
    for i = 1:max_epoch
        data_train = data_train(randperm(num_train), :);
        for j = 1:num_train
            input = data_train(j, 1:n1);
            target = data_train(j, 1+n1);
            net1 = w1 * input';
            o1 = logsig(net1);
            net2 = w2 * o1;
            o2 = logsig(net2);
            net3 = w3 * o2;
            o3 = round(net3);

            error_train(j) = target - o3;
            A = diag(o2 .* (1 - o2));
            B = diag(o1 .* (1 - o1));

            w1 = w1 - eta * error_train(j) * -1 * 1 * (w3 * A * w2 * B)' * input;
            w2 = w2 - eta * error_train(j) * -1 * 1 * (w3 * A)' * o1';
            w3 = w3 - eta * error_train(j) * -1 * 1 * o2';
        end

        % Evaluation loop for training set
        for j = 1:num_train
            input = data_train(j, 1:n1);
            target = data_train(j, 1+n1);
            net1 = w1 * input';
            o1 = logsig(net1);
            net2 = w2 * o1;
            o2 = logsig(net2);
            net3 = w3 * o2;
            o3 = round(net3);
            output_train(j) = o3;
            error_train(j) = target - o3;
        end

        mse_train(fold) = mse(error_train);

        % Evaluation loop for testing set
        for j = 1:num_test
            input = data_test(j, 1:n1);
            target = data_test(j, 1+n1);
            net1 = w1 * input';
            o1 = logsig(net1);
            net2 = w2 * o1;
            o2 = logsig(net2);
            net3 = w3 * o2;
            o3 = round(net3);
            output_test(j) = o3;
            error_test(j) = target - o3;
        end

        mse_test(fold) = mse(error_test);

        % Additional plotting code if needed
    end
end

% Calculate average performance metrics across all folds
average_mse_train = mean(mse_train);
average_mse_test = mean(mse_test);

fprintf('Average MSE (Training): %.2f\n', average_mse_train);
fprintf('Average MSE (Testing): %.2f\n', average_mse_test);

otuput_test_nn = output_test;
otuput_test_target = data_test(:, n1+1);

number_test1 = num_test;
d_t1 = zeros(number_test1, 2);
d_t2 = zeros(number_test1, 2);

for i = 1:number_test1
    if(otuput_test_target(i) == 0)
        d_t1(i, :) = [1 0];
    end
    if(otuput_test_target(i) == 1)
        d_t1(i, :) = [0 1];
    end
end

for i = 1:number_test1
    if(otuput_test_nn(i) == 0)
        d_t2(i, :) = [1 0];
    end
    if(otuput_test_nn(i) == 1)
        d_t2(i, :) = [0 1];
    end
end

figure(5);
plotconfusion(d_t1', d_t2');

otuput_train_nn = output_train;
otuput_train_target = data_train(:, n1+1);

number_train = num_train;
d_t1 = zeros(number_train, 2);
d_t2 = zeros(number_train, 2);

for i = 1:number_train
    if(otuput_train_target(i) == 0)
        d_t1(i, :) = [1 0];
    end
    if(otuput_train_target(i) == 1)
        d_t1(i, :) = [0 1];
    end
end

for i = 1:number_train
    if(otuput_train_nn(i) == 0)
        d_t2(i, :) = [1 0];
    end
    if(otuput_train_nn(i) == 1)
        d_t2(i, :) = [0 1];
    end
end

figure(6);
plotconfusion(d_t1', d_t2');

figure(2);
plotregression(otuput_train_target, otuput_train_nn, 'Regression Test');

figure(3);
plotregression(otuput_test_target, otuput_test_nn, 'Regression Train');
