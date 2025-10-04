classdef RLTrainingCurvePlotter < handle
    % PLATOONINGTRAININGCURVEPLOTTER
    % This is a helper class for generating a custom training curve plot

    % Copyright 2021 The MathWorks, Inc.

    properties
        StopTraining (1,1) logical = false
    end
    properties (Access = private)
        Figure   % figure object
        LineARPS % average reward per step line
        LineCR   % cumulative reward line
        LineQ0   % q0 initial expected return line
        LineC0   % c0 initial expected cost line
    end
    methods
        function this = RLTrainingCurvePlotter()
            % construct the figure and components

            % figure
            f = uifigure;
            f.Name = "Training Curves";
            f.CloseRequestFcn = @(src,ed) delete(this);

            g1 = uigridlayout(f);
            g1.ColumnWidth = {'1x'};
            g1.RowHeight = {'1x','1x','fit'};

            % axis
            ha1 = uiaxes(g1);
            grid(ha1,"on");
            ha1.XLabel.String = "episode #";
            ha1.YLabel.String = "average reward per step";
            title(ha1,"Training Curves")

            ha2 = uiaxes(g1);
            grid(ha2,"on");
            ha2.XLabel.String = "episode #";
            ha2.YLabel.String = "cumulative reward";

            % create the animation lines
            lineARPS = animatedline(ha1,Marker="none",LineStyle="-",Color="#0072BD"); % blue
            lineCR   = animatedline(ha2,Marker="none",LineStyle="-",Color="#0072BD"); % blue
            lineQ0   = animatedline(ha2,Marker="none",LineStyle="-",Color="#EDB120"); % orange
            lineC0   = animatedline(ha2,Marker="none",LineStyle="-",Color="#EE2E31"); % red

            % stop button
            btn = uibutton(g1,'Text','Stop');
            btn.ButtonPushedFcn = @(src,ed)stopButtonPushedFcn(this,src,ed);

            this.Figure = f;
            this.LineARPS = lineARPS;
            this.LineCR   = lineCR;
            this.LineQ0   = lineQ0;
            this.LineC0   = lineC0;
        end
        function delete(this)
            delete(this.Figure);
        end
        function update(this,i,arps,cr,q0,c0)
            % update the lines given average reward, cumulative reward, and
            % q0
            addpoints(this.LineARPS,i,arps);
            addpoints(this.LineCR  ,i,cr);
            addpoints(this.LineQ0  ,i,q0);
            addpoints(this.LineC0  ,i,c0);
            drawnow;
        end
    end
    methods (Access = private)
        function stopButtonPushedFcn(this,btn,~)
            % if the stop button is pushed set StopTraining = true and
            % disable the button
            btn.Enable = 'off';
            this.StopTraining = true;
        end
    end
end