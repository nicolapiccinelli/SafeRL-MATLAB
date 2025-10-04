function Experiences = batchExperienceCostArray(ExpStructArray,ObservationDimension,ActionDimension)
% BATCHEXPERIENCEARRAY

% Revised: 8-9-2021
% Copyright 2021 The MathWorks, Inc.

if isempty(ExpStructArray)
    Experiences = struct.empty;
else
    % batch observation, next observation
    for ct = 1:numel(ObservationDimension)
        BatchDim = numel(ObservationDimension{ct})+1;
        % Observation
        Observation = arrayfun(@(x) (x.Observation{ct}), ExpStructArray, 'UniformOutput', false);
        ObservationArray{ct} = cat(BatchDim, Observation{:});
        % NextObservation
        NextObservation = arrayfun(@(x) (x.NextObservation{ct}), ExpStructArray, 'UniformOutput', false);
        NextObservationArray{ct} = cat(BatchDim, NextObservation{:});
    end

    for ct = 1:numel(ActionDimension)
        BatchDim = numel(ActionDimension{ct})+1;
        % Action
        Action = arrayfun(@(x) (x.Action{ct}), ExpStructArray, 'UniformOutput', false);
        ActionArray{ct} = cat(BatchDim, Action{:});
    end

    Experiences.Observation = ObservationArray;
    Experiences.Action = ActionArray;
    Experiences.Reward = [ExpStructArray.Reward];
    Experiences.NextObservation = NextObservationArray;
    Experiences.IsDone = [ExpStructArray.IsDone];
    Experiences.Cost = [ExpStructArray.Cost];
end