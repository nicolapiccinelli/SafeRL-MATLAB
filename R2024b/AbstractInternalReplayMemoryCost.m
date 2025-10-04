classdef AbstractInternalReplayMemoryCost < matlab.mixin.Copyable
    % ABSTRACTINTERNALREPLAYMEMORY: Interface for internal replay memory

    % Copyright 2021 The MathWorks Inc.

    properties
        MaxLength
    end

    properties (SetAccess = private)
        ObservationInfo_
        ActionInfo_
    end

    properties (SetAccess = private, Dependent)
        ObservationDimension
        ActionDimension
    end

    %======================================================================
    % Public API
    %======================================================================
    methods
        function obj = AbstractInternalReplayMemoryCost(ObsInfo,ActInfo,MaxLength)
            obj.MaxLength = MaxLength;
            obj.ObservationInfo_ = ObsInfo;
            obj.ActionInfo_ = ActInfo;
        end

        function append(obj,Experiences,DataSourceID)
            if isempty(Experiences)
                return;
            end
            append_(obj,Experiences,DataSourceID);
        end

        function reset(obj)
            reset_(obj);
        end

        function [Experiences,Mask, Idx, Weights] = sample(obj,BatchSize,SequenceLength,NStepHorizon,DiscountFactor,DataSourceID)
            % [DATA,MASK] = sample(REPLAYMEMORY,BATCHSIZE,SEQUENCELENGTH,STREAMID)
            % return scalar experience struct DATA with 5 fields
            % (Observation, Action, Reward, NextObservation, IsDone).
            % Each field has batched sequence data sampled from storage(s) in
            % REPLAYMEMORY. Each field has data in the form
            % DataSize-by-BatchSize-by-SequenceLength
            %
            %   - If STREAMID is not specified, and replay only has default
            %   storage, sample DATA from the default storage
            %   - If STREAMID is not specified, and REPLAYMEMORY has
            %   multiple storages, evenly sample DATA from all storage
            %   except the default storage
            %   - If STREAMID is specified, evenly sample DATA from storage
            %   in STREAMID vector

            [Experiences,Mask, Idx, Weights] = sample_(obj,BatchSize,SequenceLength,NStepHorizon,DiscountFactor,DataSourceID);
            if SequenceLength < 2
                Experiences = batchExperience(obj, Experiences);
            else
                Experiences = sequenceExperience(obj, Experiences, SequenceLength);
            end
            if ~isempty(Mask)
                % Mask from sample_ is (batchSize*SequenceLength) x
                % 1. Hence, it is necessary to reshape the size to 1 x
                % batchSize x sequenceLength. To correctly reshape Mask, it
                % first reshapes [1 SequenceLength BatchSize], and then
                % permutes 2nd and 3rd dimension.
                Mask = reshape(Mask,[1 SequenceLength BatchSize]);
                Mask = permute(Mask, [1 3 2]);
            end
        end

        function Length = getLength(obj)
            Length = getLength_(obj);
        end

        function ObservationInfo = getObservationInfo(obj)
            ObservationInfo = obj.ObservationInfo_;
        end

        function ActionInfo = getActionInfo(obj)
            ActionInfo = obj.ActionInfo_;
        end

        function Experiences = allExperiences(obj, ConcatenateMode)
            % allExperiences(obj) return struct array of experiences
            % allExperiences(obj,"ConcatenateMode","batch") return a struct
            %   of experience concatenated along the batch dimension
            % allExperiences(obj,"ConcatenateMode","sequence") return a
            %   struct of experience concatenated along the batch dimension

            Experiences = allExperiences_(obj);
            switch ConcatenateMode
                case "batch"
                    Experiences = batchExperience(obj, Experiences);
                case "sequence"
                    Experiences = sequenceExperience(obj, Experiences, numel(Experiences));
            end
        end

        function resize(obj,newLength)
            resize_(obj,newLength);
        end

        function [Experiences,Mask] = getExperiences(obj,Indices,SequenceLength,DataSourceID)
            % [DATA,MASK] = getExperiences(REPLAYMEMORY,INDICES)
            % samples specific scalar experience struct DATA with 5 fields
            % (Observation, Action, Reward, NextObservation, IsDone) given
            % their indices in the replay memory specified by INDICES. Each
            % field has batched sequence data sampled from storage(s) in
            % REPLAYMEMORY. Each field has data in the form
            % DataSize-by-BatchSize-by-SequenceLength.
            %
            %   - If DATASOURCEID is not specified, evenly sample DATA from
            %   the buffer
            %   - If DATASOURCEID is specified, sample DATA from
            %   DATASOURCEID source

            [Experiences,Mask] = getExperiences_(obj,Indices, SequenceLength,DataSourceID);
            if SequenceLength < 2
                Experiences = batchExperience(obj, Experiences);
            else
                Experiences = sequenceExperience(obj, Experiences, SequenceLength);
            end
            if ~isempty(Mask)
                % Mask from getExperiences_ is (batchSize*SequenceLength) x
                % 1. Hence, it is necessary to reshape the size to 1 x
                % batchSize x sequenceLength. To correctly reshape Mask, it
                % first reshapes [1 SequenceLength BatchSize], and then
                % permutes 2nd and 3rd dimension.
                BatchSize = numel(Indices);
                Mask = reshape(Mask,[1 SequenceLength BatchSize]);
                Mask = permute(Mask, [1 3 2]);
            end
        end
    end

    %======================================================================
    % Abstract methods
    %======================================================================
    methods (Abstract, Access = protected)
        append_(obj,Experiences,DataSourceID)
        reset_(obj)
        [Data,Mask] = sample_(obj,BatchSize,SequenceLength,NStepHorizon,DiscountFactor,DataSourceID)
        Length = getLength_(obj)
        Experiences = allExperiences_(obj)
        resize_(obj,newLength)
        [Data,Mask] = getExperiences_(obj,Indices,SequenceLength,DataSourceID)
    end

    %======================================================================
    % Public Util
    %======================================================================
    methods
        function Experiences = batchExperience(obj, ExpStructArray)
            % EXPERIENCES = batchExperience(obj, EXPSTRUCTARRAY) return
            % scalar struct EXPERIENCE with 5 fields (Observation, Action,
            % Reward, NextObservation, IsDone). Each field has batched
            % value from column vector of struct array ExpStructArray.
            %
            % e.g. BatchSize experiences, 2 observation channels, 1 action
            % channel.
            %   ExpStructArray.Observation = {rand([4 4 2]); rand([4 1])}
            %   ExpStructArray.Action = {rand([1 3])}
            %   ExpStructArray.Reward = rand
            %   ExpStructArray.NextObservation = {rand([4 4 2]); rand([4 1])}
            %   ExpStructArray.IsDone = false
            %   ExpStructArray = repmat(ExpStructArray,BatchSize,1);
            %
            %   >> Experiences = batchExperience(obj, ExpStructArray)
            %
            %   => Experiences.Observation = {[4 4 2 BatchSize}; [4 1 BatchSize]}
            %   => Experiences.Action = {1 3 BatchSize]}
            %   => Experiences.NextObservation = {[4 4 2 BatchSize}; [4 1 BatchSize]}
            %   => size(Experiences.Reward) = [1 BatchSize]
            %   => size(Experiences.IsDone) = [1 BatchSize]

            Experiences = batchExperienceCostArray(...
                ExpStructArray,obj.ObservationDimension,obj.ActionDimension);
        end

        function Experiences = sequenceExperience(obj, ExpStructArray, SequenceLength)
            % EXPERIENCES = sequenceExperience(obj, EXPSTRUCTARRAY, BATCHSIZE, SEQUENCELENGTH) return
            % scalar struct EXPERIENCE with 5 fields (Observation, Action,
            % Reward, NextObservation, IsDone). Each field has batched
            % value from column vector of struct array ExpStructArray
            % (SequenceLength*BatchSize elements)
            %
            % e.g. BatchSize experiences, 2 observation channels, 1 action
            % channel.
            %   ExpStructArray.Observation = {rand([4 4 2]); rand([4 1])}
            %   ExpStructArray.Action = {rand([1 3])}
            %   ExpStructArray.Reward = rand
            %   ExpStructArray.NextObservation = {rand([4 4 2]); rand([4 1])}
            %   ExpStructArray.IsDone = false
            %   ExpStructArray = repmat(ExpStructArray,SequenceLength*BatchSize);
            %
            %   >> Experiences = sequenceExperience(obj, ExpStructArray)
            %
            %   => Experiences.Observation = {[4 4 2 BatchSize SequenceLength}; [4 1 BatchSize SequenceLength]}
            %   => Experiences.Action = {1 3 BatchSize SequenceLength]}
            %   => Experiences.NextObservation = {[4 4 2 BatchSize SequenceLength}; [4 1 BatchSize SequenceLength]}
            %   => size(Experiences.Reward) = [1 BatchSize SequenceLength]
            %   => size(Experiences.IsDone) = [1 BatchSize SequenceLength]

            Experiences = rl.replay.sequenceExperienceArray(...
                ExpStructArray,obj.ObservationDimension,obj.ActionDimension,SequenceLength);
        end

        function value = get.ObservationDimension(obj)
            value = {obj.ObservationInfo_.Dimension};
        end

        function value = get.ActionDimension(obj)
            value = {obj.ActionInfo_.Dimension};
        end
    end
end