function [Weights1, Weights2, deltaW1, deltaW2] = update_weights(Weights1, Weights2, Conn1, ...
    LearnRate, Beta, HiddenBeta, Inputs1, Inputs2)
% Step 3: weight changes, then the weight update
%   deltaW1, deltaW2 - the weight changes (returned so they can be printed)

% Weight changes
% Weights into Out: from y1, y2, y3, x1, x2
deltaW2 = zeros(1,length(Inputs2));
for j = 1:length(Inputs2)
    deltaW2(j) = weight_change(LearnRate, Beta, Inputs2(j));
end
% Weights into the hidden units (only the connections that exist)
[NHIDDENS,NINPUTS] = size(Weights1);
deltaW1 = zeros(NHIDDENS,NINPUTS);
for h = 1:NHIDDENS
    for i = 1:NINPUTS
        if Conn1(h,i) == 1
            deltaW1(h,i) = weight_change(LearnRate, HiddenBeta(h), Inputs1(i));
        end
    end
end

% Update: w_new = w_old + dw (all the changes are found first, then added)
Weights2 = Weights2 + deltaW2;
Weights1 = Weights1 + deltaW1;
end


function dw = weight_change(LearnRate, BetaTo, OutFrom)
% dw = LearnRate * beta of the unit the weight goes into
%                * output of the unit the weight comes from
dw = LearnRate*BetaTo*OutFrom;
end
