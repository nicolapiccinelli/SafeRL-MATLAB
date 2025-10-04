classdef PolicyProcessExperienceCost < matlab.System
% PolicyProcessExperienceCost

% Revised: 6-1-2021
% Copyright 2021 The MathWorks, Inc.

    properties (Nontunable)
        % Experience processor
        ExperienceProcessor = [];

        % Observation interface
        ObservationInterface;

        % Action interface
        ActionInterface;

        % Block ID
        BlockID;
    end
    properties (Access = private)
        % the internal processor will either point to the one provided by
        % the parent block mask or the resolved processor
        ExperienceProcessor_

    end

    methods 
        function this = PolicyProcessExperienceCost(varargin)
            setProperties(this,nargin,varargin{:});
        end
    end
    methods (Access = protected)
        function stopsim = outputImpl(this,observation,last_observation,last_action,reward,isdone,cost) %#ok<INUSD>
            assert(~isempty(this.ExperienceProcessor_));
            % check if we need to stop the sim
            stopsim = isdone > 0 || maxStepsReachedPreProcessExperience(this.ExperienceProcessor_);
        end

        function updateImpl(this,observation,last_observation,last_action,reward,isdone,cost)
            % form the experience
            simTime = getCurrentTime(this);
            experience.NextObservation  = SL2sig(this.ObservationInterface,observation     );
            experience.Observation      = SL2sig(this.ObservationInterface,last_observation);
            experience.Action           = SL2sig(this.ActionInterface     ,last_action     );
            experience.Reward           = double(reward);
            experience.Cost             = double(cost);
            experience.IsDone           =  uint8(isdone);

            % "step" the experience
            processExperience(this.ExperienceProcessor_,experience,simTime);
        end

        function setupImpl(this) 
            sts = getSampleTime(this);
            % error if the block inherits a fixed in minor step sample time
            % (Ts == 0)
            if strcmp(sts.Type,'Fixed In Minor Step')
                blk = regexprep(this.BlockID,'\n',' ');
                h = sprintf('<a href="matlab: open_and_hilite_hyperlink(''%s'',''error'')">%s</a>',...
                    blk,blk);
                error(message('rl:block:errFIMNotSupported',h))
            end
            resolveExperienceProcessor_(this);
        end
        function resetImpl(this)
            resolveExperienceProcessor_(this);
            reset(this.ExperienceProcessor_);
        end
        function releaseImpl(~)
        end

        function loadObjectImpl(this,s,wasLocked)
            % Needed for fast restart
            
            % Set public properties and states
            loadObjectImpl@matlab.System(this,s,wasLocked);

            % resolve the experience processor after OP load
            resolveExperienceProcessor_(this);
        end
        function s = saveObjectImpl(this)
            % Needed for fast restart
            
            % Set public properties and states
            s = saveObjectImpl@matlab.System(this);
        end
        function varargout = isInputDirectFeedthroughImpl(~,~)
            % isdone is direct feedthrough
            [varargout{1:nargout}] = deal(false);
            varargout{end} = true;
        end
        function stopsim = getOutputSizeImpl(~)
            stopsim = [1 1];
        end
        function stopsim = isOutputComplexImpl(~)
            stopsim = false;
        end
        function stopsim = getOutputDataTypeImpl(~)
            stopsim = "logical";
        end
        function stopsim = isOutputFixedSizeImpl(~)
            stopsim = true;
        end
    end
    methods (Access = private)
        function resolveExperienceProcessor_(this)
            resolvedExpProcessor = rl.env.internal.ExperienceProcessorInstance.get(this.BlockID);
            if isempty(resolvedExpProcessor)
                this.ExperienceProcessor_ = this.ExperienceProcessor;
            else
                this.ExperienceProcessor_ = resolvedExpProcessor;
            end
        end
    end

    methods(Access = protected,Static)
        function simMode = getSimulateUsingImpl
            simMode = "Interpreted execution";
        end
    end

end