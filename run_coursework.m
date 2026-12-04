% Incremental backpropagation for the coursework network
% 2 inputs x1, x2, 3 sigmoid hidden units y1, y2, y3, 1 summation output
% unit Out, no biases, plus direct connections from the inputs to the
% output (w2 and w5).
% Trains for one epoch (one pass through the two training examples).
%
% Files:
%   run_coursework.m  - this main script: the data, the training loop and
%                       printing the results
%   forward_pass.m    - Step 1: net_input and sigmoid formulas
%   backward_pass.m   - Step 2: output_beta and hidden_beta formulas
%   update_weights.m  - Step 3: weight_change formula and the update
clear all; clc             % start clean: remove old variables and old output

% ---------------- Data ----------------
% Training examples: each column is one example [x1; x2]
Patterns = [0 1; 1 0];
Desired  = [1 1];          % target for each example
NPATS = size(Patterns,2);  % number of examples (columns)
% LearnRate is eta, given in the coursework
LearnRate = 0.2;
NEPOCHS = 1;               % the coursework asks for one epoch
% One epoch is not the end of the training. Each example is seen only once
% and the steps are small (LearnRate = 0.2), so the outputs are still below
% the target 1. To train the network fully NEPOCHS has to be bigger, and the
% loop would stop after the last epoch, or earlier when the error is under a
% limit (like TSS_Limit in bpnnxor.m).

% Initial weights
%    w1   w2    w3   w4   w5    w6   w7   w8    w9
w = [0.3 -0.1  0.1  0.3  0.1  -0.1  0.4 -0.1  0.2];

% Weights1(h,i) = weight from input i to hidden unit h (0 = no connection)
Weights1 = [w(1) 0;        % w1: x1->y1
    w(3) w(4);     % w3: x1->y2,  w4: x2->y2
    0    w(6)];    % w6: x2->y3
% Conn1(h,i) = 1 if input i is connected to hidden unit h. It is needed because
% without it the missing connections (the 0s above) would get a weight change.
Conn1 = [1 0;
    1 1;
    0 1];
% Weights2 = weights into the output from y1, y2, y3, x1, x2
% (w9, w8, w7 come from the hidden units, w2 and w5 are the direct connections)
Weights2 = [w(9) w(8) w(7) w(2) w(5)];
% --------------------------------------

fprintf('Initial weights w1-w9: %s\n', sprintf('%.4f ', w));

for epoch = 1:NEPOCHS
    % Incremental training: the weights are updated after every example, so
    % example 2 uses the weights that example 1 left
    for p = 1:NPATS
        % x1 and x2 of this example
        Inputs1 = Patterns(:,p);

        % ---- Step 1: forward pass ----
        [Hidden, Inputs2, Out] = forward_pass(Weights1, Weights2, Inputs1);

        % ---- Step 2: backward pass ----
        [Beta, HiddenBeta] = backward_pass(Weights2, Hidden, Out, Desired(p));

        % ---- Step 3: weight changes and update ----
        [Weights1, Weights2, deltaW1, deltaW2] = update_weights(Weights1, Weights2, Conn1, ...
            LearnRate, Beta, HiddenBeta, Inputs1, Inputs2);

        % ---- Print the results for this example ----
        fprintf('\nEpoch %d, example %d: x1 = %d, x2 = %d, target = %d\n', epoch, p, Inputs1(1), Inputs1(2), Desired(p));
        fprintf('Forward pass:  y1 y2 y3 = %.4f %.4f %.4f   Out = %.4f\n', Hidden, Out);
        fprintf('Backward pass: Beta Out = %.4f   Betas y1 y2 y3 = %.4f %.4f %.4f\n', Beta, HiddenBeta);
        fprintf('Weight changes w1-w9: %s\n', sprintf('%.4f ', weights_to_list(deltaW1, deltaW2)));
        fprintf('New weights w1-w9: %s\n', sprintf('%.4f ', weights_to_list(Weights1, Weights2)));
    end
end


function list = weights_to_list(W1, W2)
% Puts the weights (or the changes) in the order w1 ... w9 for printing,
% because they are stored in two matrices (W1 and W2) in a different order
list = [W1(1,1) W2(4) W1(2,1) W1(2,2) W2(5) W1(3,2) W2(3) W2(2) W2(1)];
end
