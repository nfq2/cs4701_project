function names = render_leduc_figures(inputDir, outputDir)
%RENDER_LEDUC_FIGURES Draw editable figures from the evaluation chart tables.
%   render_leduc_figures(inputDir, outputDir) reads the CSV tables produced
%   by the Python chart exporter. MATLAB writes a PNG and a native FIG for
%   each chart. GNU Octave can run the same source for PNG previews.

if nargin ~= 2 || ~exist(inputDir, 'dir')
    error('Specify an existing chart input directory and an output directory.');
end
if ~exist(outputDir, 'dir'), mkdir(outputDir); end
matched = readData(fullfile(inputDir, 'matchup.csv'));
names = {};
names{end+1} = saveChart(matrixChart(matched), outputDir, 'all-matchups');
names{end+1} = saveChart(humanChart(matched), outputDir, 'human-vs-agents');
sources = {'qlearning', 'supervised', 'bayesian', 'hosted','agent-response-counts','agent-response-counts','agent-response-counts','extended-standings','extended-pairwise'};
stems = {'qlearning-checkpoints', 'supervised-data-size', 'bayesian-calibration', 'hosted-decisions','agent-response-bet','agent-response-raise','agent-response-call','extended-standings','extended-matchups'};
draw = {@qChart, @supervisedChart, @bayesChart, @hostedChart,@(d) responseChart(d,'bet'),...
    @(d) responseChart(d,'raise'),@(d) responseChart(d,'call'),@extendedStandings,@extendedMatrix};
for i = 1:numel(sources)
    path = fullfile(inputDir, [sources{i} '.csv']);
    if exist(path, 'file')
        data = readData(path);
        if ~strcmp(sources{i}, 'hosted') || any(strcmp(data.status, 'measured'))
            names{end+1} = saveChart(draw{i}(data), outputDir, stems{i});
            continue
        end
    end
    % Remove retired generated charts when refreshing the same output directory.
    stale = {'.png', '.fig'};
    for k = 1:numel(stale)
        path = fullfile(outputDir, [stems{i} stale{k}]);
        if exist(path, 'file'), delete(path); end
    end
end
end

function data = readData(path)
[fid, message] = fopen(path, 'rt');
if fid < 0, error('Cannot open chart data %s: %s', path, message); end
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fields = strsplit(strtrim(fgetl(fid)), ',');
textFields = {'situation','agent','opponent','status','replicate_unit','split','method','forecast','model'};
types = repmat({'%f'}, size(fields));
types(ismember(fields, textFields)) = {'%q'};
values = textscan(fid, [types{:}], 'Delimiter', ',', 'ReturnOnError', false);
for i = 1:numel(fields), data.(fields{i}) = values{i}; end
end

function stem = saveChart(fig, dest, stem)
closer = onCleanup(@() close(fig)); %#ok<NASGU>
set(fig, 'PaperPositionMode', 'auto', 'InvertHardcopy', 'off');
if exist('OCTAVE_VERSION', 'builtin')
    print(fig, fullfile(dest, [stem '.png']), '-dpng', '-r160');
else
    % Store a visible, editable figure when reopened by double-clicking its FIG.
    set(fig, 'Visible', 'on');
    savefig(fig, fullfile(dest, [stem '.fig']));
    if exist('exportgraphics', 'file')
        exportgraphics(fig, fullfile(dest, [stem '.png']), 'Resolution', 180, 'BackgroundColor', 'white');
    else
        print(fig, fullfile(dest, [stem '.png']), '-dpng', '-r180');
    end
end
end

function [fig, page] = pageFrame(name, detail, pixels)
fig = figure('Name',name,'NumberTitle','off','Visible','off','Color','white',...
    'Units','pixels','Position',[30 30 pixels(1) pixels(2)],'DefaultAxesFontName','Helvetica',...
    'DefaultTextFontName','Helvetica','DefaultAxesFontSize',10,'DefaultTextInterpreter','none');
page = axes('Parent',fig,'Units','normalized','Position',[0 0 1 1],'XLim',[0 1],'YLim',[0 1],'Visible','off');
label(page,.045,.948,name,23,'bold',[.10 .17 .20],'left');
label(page,.045,.889,detail,11,'normal',[.24 .31 .34],'left');
end

function t = label(ax,x,y,str,sz,weight,ink,align)
t = text(ax,x,y,str,'HorizontalAlignment',align,'VerticalAlignment','middle',...
    'FontSize',sz,'FontWeight',weight,'Color',ink,'Interpreter','none','Clipping','off');
end

function ax = chartAxes(fig, pos)
ax = axes('Parent',fig,'Units','normalized','Position',pos,'Color','white','Box','off',...
    'FontSize',10,'XColor',[.26 .31 .32],'YColor',[.26 .31 .32],'TickDir','out','LineWidth',.8,...
    'TickLabelInterpreter','none','GridColor',[.85 .88 .87],'GridAlpha',1);
hold(ax,'on');
end

function n = player(key)
keys = {'random','bayesian','qlearning','supervised','llm','llm-memory','cfr','human',...
    'mlp','lookup','deployed','selected','uniform_legal','action_conditioned','card_removal_prior'};
labels = {'Random','Bayesian','Q-learning','Supervised','LLM','LLM + memory','CFR','Human',...
    'Neural network','Lookup table','Deployed','Selected','Uniform legal','Action-conditioned','Card-removal prior'};
i = find(strcmp(keys,key),1);
if isempty(i), n = key; else, n = labels{i}; end
end

function c = palette(i)
colors = [32 116 94; 166 70 73; 50 108 148; 101 85 138; 120 96 43; 65 83 91; 143 71 124] / 255;
c = colors(mod(i-1,size(colors,1))+1,:);
end

function s = num(v)
if ~isfinite(v), s = '?'; else, s = sprintf('%g',v); end
end

function s = sample(actual, planned)
if ~isfinite(actual), actual = 0; end
if isfinite(planned) && planned > 0
    s = sprintf('%s/%s',num(actual),num(planned));
else
    s = num(actual);
end
end

function fig = matrixChart(d,keys,heading)
if nargin == 1
keys = {'random','bayesian','qlearning','supervised','llm','llm-memory','cfr','human'};
heading = 'Matched head-to-head payoffs';
end
detail = 'Net chips per hand for the row player against the column opponent. Positive values favor the row player.';
[fig,page] = pageFrame(heading,detail,[1270 800]);
n = numel(keys);
ax = chartAxes(fig,[.13 .11 .835 .685]);
set(ax,'XLim',[.5 n+.5],'YLim',[.5 n+.5],'YDir','reverse','XTick',1:n,'YTick',1:n,...
    'XTickLabel',cellfun(@player,keys,'UniformOutput',false),'YTickLabel',cellfun(@player,keys,'UniformOutput',false),...
    'XAxisLocation','top','TickLength',[0 0],'FontSize',11);
measured = strcmp(d.status,'measured') & isfinite(d.chips_per_hand);
bound = max(abs(d.chips_per_hand(measured)));
if isempty(bound) || bound == 0, bound = 1; end
for row = 1:n
    for col = 1:n
        k = find(strcmp(d.agent,keys{row}) & strcmp(d.opponent,keys{col}),1);
        if isempty(k), error('Missing chart row %s vs %s.',keys{row},keys{col}); end
        ink = [.12 .19 .21];
        if strcmp(d.status{k},'diagonal')
            fill = [.91 .92 .92]; lines = {'Same player'}; positions = 0;
        elseif ~measured(k)
            fill = [.97 .97 .96];
            if strcmp(d.status{k},'configuration_mismatch'), status = 'Config differs'; else, status = 'Pending'; end
            lines = {status,[sample(d.hands(k),d.planned_hands(k)) ' hands']}; positions = [-.10 .16];
        else
            value = d.chips_per_hand(k);
            base = [.98 .97 .94];
            if value < 0, edge = palette(2); else, edge = palette(1); end
            w = abs(value)/bound; fill = (1-w)*base + w*edge;
            if sum(fill.*[.2126 .7152 .0722]) < .48, ink = [1 1 1]; end
            if value == 0, score = '0.000'; else, score = sprintf('%+.3f',value); end
            count = [sample(d.hands(k),d.planned_hands(k)) ' hands'];
            if all(isfinite([d.ci95_low(k), d.ci95_high(k)]))
                lines = {score,sprintf('[%.2f, %.2f]',d.ci95_low(k),d.ci95_high(k)),count};
                positions = [-.24 .04 .29];
            else
                lines = {score,count}; positions = [-.13 .18];
            end
        end
        rectangle('Parent',ax,'Position',[col-.5 row-.5 1 1],'FaceColor',fill,'EdgeColor',[1 1 1],'LineWidth',1.5);
        for j = 1:numel(lines)
            if j == 1 && measured(k), sz = 12; weight = 'bold'; else, sz = 9; weight = 'normal'; end
            label(ax,col,row+positions(j),lines{j},sz,weight,ink,'center');
        end
    end
end
footer = 'Hands show completed / planned exposure. Brackets give 95% intervals across matches or participants when available.';
label(page,.045,.046,footer,10,'normal',[.24 .31 .34],'left');
end

function c = agentColor(key)
keys = {'bayesian','llm','cfr','supervised','qlearning','random','llm-memory'};
c = palette(find(strcmp(keys,key),1));
end

function fig = humanChart(d)
keys = {'random','bayesian','qlearning','supervised','llm','llm-memory','cfr'};
[fig,page] = pageFrame('Human results by opponent',...
    'Points show mean human net chips per hand. Each participant receives equal weight within an opponent.',[1180 640]);
ax = chartAxes(fig,[.155 .20 .43 .56]);
stats = chartAxes(fig,[.63 .20 .34 .56]); set(stats,'Visible','off','XLim',[0 1]);
for a = [ax stats], set(a,'YLim',[.5 7.5],'YDir','reverse'); end
set(ax,'YTick',1:7,'YTickLabel',cellfun(@player,keys,'UniformOutput',false),'YGrid','on');
xlabel(ax,'Human net chips per hand');
line(ax,[0 0],[.5 7.5],'Color',[.55 .59 .59],'LineStyle','--');
label(stats,.02,.05,'Hands',10,'bold',[.15 .20 .22],'left');
label(stats,.32,.05,'People',10,'bold',[.15 .20 .22],'left');
label(stats,.63,.05,'Fallbacks / decisions',10,'bold',[.15 .20 .22],'left');
limits = [0;0];
for i = 1:numel(keys)
    k = find(strcmp(d.agent,'human') & strcmp(d.opponent,keys{i}),1);
    if isempty(k), error('Missing human chart row for %s.',keys{i}); end
    estimate = d.chips_per_hand(k);
    if strcmp(d.status{k},'measured') && isfinite(estimate)
        limits(end+1) = estimate; %#ok<AGROW>
        lo = d.ci95_low(k); hi = d.ci95_high(k);
        if all(isfinite([lo hi]))
            limits = [limits(:); lo; hi]; %#ok<AGROW>
            line(ax,[lo hi],[i i],'Color',agentColor(keys{i}),'LineWidth',2);
            for x = [lo hi], line(ax,[x x],i+[-.08 .08],'Color',agentColor(keys{i})); end
        end
        plot(ax,estimate,i,'o','Color',agentColor(keys{i}),'MarkerFaceColor',agentColor(keys{i}),'MarkerSize',7);
    else
        status = 'Pending'; if strcmp(d.status{k},'configuration_mismatch'), status = 'Config differs'; end
        label(ax,.035,i,status,9,'normal',[.32 .36 .37],'left');
    end
    label(stats,.02,i,sample(d.hands(k),d.planned_hands(k)),10,'normal',[.16 .21 .23],'left');
    label(stats,.32,i,sample(d.replicates(k),d.planned_replicates(k)),10,'normal',[.16 .21 .23],'left');
    if any(strcmp(keys{i},{'llm','llm-memory'}))
        if isfinite(d.opponent_fallbacks(k)) && isfinite(d.opponent_decisions(k))
            detail = sprintf('%s / %s',num(d.opponent_fallbacks(k)),num(d.opponent_decisions(k)));
        else
            detail = 'No recorded count';
        end
    else
        detail = 'n/a';
    end
    label(stats,.63,i,detail,10,'normal',[.16 .21 .23],'left');
end
radius = max(abs(limits)); if radius == 0, radius = 1; end
xlim(ax,1.12*[-radius radius]);
label(page,.045,.062,'Whiskers show 95% participant-level intervals when available. Fallbacks are legal actions chosen without a model response.',...
    10,'normal',[.24 .31 .34],'left');
end

function [m,lo,hi] = meanCI(values)
values = values(isfinite(values)); n = numel(values);
if n == 0, m = NaN; else, m = mean(values); end
lo = NaN; hi = NaN;
if n >= 2
    % Two-sided Student t interval without the Statistics Toolbox.
    df = n-1; p = betaincinv(.05,df/2,.5);
    margin = sqrt(df*(1/p-1))*std(values)/sqrt(n);
    lo = m-margin; hi = m+margin;
end
end

function h = curve(ax,x,levels,values,color,index,connect)
means = nan(size(x)); markers = {'o','s','^','d','v'};
for i = 1:numel(x)
    [means(i),lo,hi] = meanCI(values(levels == x(i)));
    if isfinite(lo)
        line(ax,[x(i) x(i)],[lo hi],'Color',.65*color+.35,'LineWidth',1.1);
    end
end
style = '-'; if ~connect, style = 'none'; end
h = plot(ax,x,means,'Color',color,'LineStyle',style,'LineWidth',1.8,'Marker',markers{mod(index-1,5)+1},...
    'MarkerFaceColor','white','MarkerSize',6);
end

function legendRow(page,handles,labels,pos)
% Draw the legend in figure coordinates so its placement survives headless export.
y = pos(2)+pos(4)/2; slot = pos(3)/numel(handles);
for i = 1:numel(handles)
    x = pos(1)+(i-1)*slot;
    color = get(handles(i),'Color');
    line('Parent',page,'XData',[x x+.024],'YData',[y y],'Color',color,'LineWidth',1.7);
    line('Parent',page,'XData',x+.012,'YData',y,'Marker',get(handles(i),'Marker'),...
        'Color',color,'MarkerFaceColor','white','MarkerSize',5,'LineStyle','none');
    label(page,x+.030,y,labels{i},10,'normal',[.15 .21 .23],'left');
end
end

function s = shortHands(x)
if x >= 1000, s = sprintf('%gk',x/1000); else, s = num(x); end
end

function fig = qChart(d)
dev = strcmp(d.split,'development'); held = strcmp(d.split,'held_out');
settings = unique([d.alpha(dev),d.gamma(dev)],'rows');
opponents = unique(d.opponent(dev),'stable'); n = numel(opponents);
checkpoints = unique(d.training_hands(dev))'; final = checkpoints(end); testX = final*1.35;
head = sprintf('Development uses %d training seeds and held-out evaluation uses %d. Each seed contributes one payoff per checkpoint and opponent.',...
    numel(unique(d.training_seed(dev))),numel(unique(d.training_seed(held))));
[fig,page] = pageFrame('Q-learning across training checkpoints',head,[1220 650]);
series = cell(1,size(settings,1)); captions = cell(size(series));
for j = 1:n
    w = .89/n; ax = chartAxes(fig,[.075 + (j-1)*w .25 w-.065 .46]);
    set(ax,'YGrid','on');
    opponent = strcmp(d.opponent,opponents{j});
    for i = 1:size(settings,1)
        use = opponent & d.alpha == settings(i,1) & d.gamma == settings(i,2);
        mask = use & dev; color = palette(i);
        h = curve(ax,checkpoints,d.training_hands(mask),d.chips_per_hand(mask),color,i,true);
        if j == 1
            series{i} = h; captions{i} = sprintf('alpha %g, gamma %g',settings(i,:));
        end
        test = use & held & d.training_hands == final;
        if any(test)
            curve(ax,testX,repmat(testX,sum(test),1),d.chips_per_hand(test),color,i,false);
        end
    end
    lim = ylim(ax); div = (final+testX)/2;
    line(ax,[div div],lim,'Color',[.62 .65 .65],'LineStyle',':');
    ylim(ax,lim);
    tickLabels = cellfun(@shortHands,num2cell(checkpoints),'UniformOutput',false);
    set(ax,'XTick',[checkpoints testX],'XTickLabel',[tickLabels {[shortHands(final) ' test']}],...
        'XLim',[max(0,min(checkpoints)-final*.05) testX+final*.1]);
    title(ax,['Against ' player(opponents{j})],'FontSize',13,'FontWeight','bold');
    xlabel(ax,'Self-play training hands'); ylabel(ax,'Net chips per hand');
end
legendRow(page,[series{:}],captions,[.14 .10 .76 .045]);
label(page,.045,.04,'Vertical whiskers show 95% intervals across training seeds. The selected setting was evaluated on separate held-out seeds.',...
    10,'normal',[.24 .31 .34],'left');
end

function fig = supervisedChart(d)
sizes = unique(d.training_hands)'; methods = unique(d.method,'stable');
opponents = unique(d.opponent,'stable');
detail = sprintf('Means across %d training seeds. Each held-out test has %s decisions and each payoff match has %s hands.',...
    numel(unique(d.seed)),num(d.test_decisions(1)),num(d.match_hands(1)));
[fig,page] = pageFrame('Supervised imitation by training-set size',detail,[1220 650]);
axesList = {chartAxes(fig,[.09 .28 .36 .43]), chartAxes(fig,[.58 .28 .36 .43])};
for j = 1:2
    ax = axesList{j}; set(ax,'XLim',[min(sizes)*.75 max(sizes)*1.3],'XTick',sizes,...
        'XTickLabel',cellfun(@shortHands,num2cell(sizes),'UniformOutput',false),...
        'XScale','log','YGrid','on','XMinorTick','off');
    if j == 1
        names = methods;
        title(ax,'Agreement with the CFR teacher','FontSize',13);
        ylabel(ax,'Held-out top-action agreement (%)');
    else
        names = opponents;
        title(ax,'Neural-network payoff by opponent','FontSize',13);
        ylabel(ax,'Net chips per hand');
    end
    handles = cell(1,numel(names));
    for i = 1:numel(names)
        if j == 1
            % Classification metrics are repeated for each match opponent.
            mask = strcmp(d.method,names{i}) & strcmp(d.opponent,opponents{1});
            vals = 100*d.top_action_agreement(mask);
        else
            mask = strcmp(d.opponent,names{i}) & strcmp(d.method,'mlp');
            vals = d.chips_per_hand(mask);
        end
        color = palette(i);
        if j == 2, color = agentColor(names{i}); end
        handles{i} = curve(ax,sizes,d.training_hands(mask),vals,color,i,true);
    end
    xlabel(ax,'Training hands (log scale)');
    left = .09 + .48*(j-1);
    legendRow(page,[handles{:}],cellfun(@player,names,'UniformOutput',false),[left .12 .38 .045]);
end
label(page,.045,.04,'Vertical whiskers show 95% intervals across training seeds for each data size.',...
    10,'normal',[.24 .31 .34],'left');
end

function fig = bayesChart(d)
[fig,page] = pageFrame('Bayesian forecast calibration',...
    'Held-out decisions grouped by forecast confidence. Points on the diagonal have matching confidence and observed accuracy.',[1200 670]);
kinds = {'action','opponent_rank'}; headings = {'Opponent action','Opponent private rank'};
for j = 1:numel(kinds)
    ax = chartAxes(fig,[.10 + .48*(j-1) .26 .34 .47]); set(ax,'XGrid','on','YGrid','on');
    line(ax,[0 1],[0 1],'Color',[.54 .57 .57],'LineStyle','--','LineWidth',1.3);
    subset = strcmp(d.forecast,kinds{j}); names = unique(d.model(subset),'stable');
    handles = cell(1,numel(names));
    for i = 1:numel(names)
        sel = find(subset & strcmp(d.model,names{i}) & d.count > 0);
        [~,order] = sort(d.bin(sel)); sel = sel(order); color = palette(i);
        markers = {'o','s','^','d'};
        handles{i} = plot(ax,d.mean_confidence(sel),d.accuracy(sel),'Marker',markers{mod(i-1,4)+1},...
            'MarkerSize',6,'MarkerFaceColor','white','Color',color,'LineWidth',1.7);
    end
    counts = unique(d.decisions(subset));
    if isempty(counts), heading = headings{j}; else, heading = sprintf('%s (%s decisions)',headings{j},num(counts(1))); end
    title(ax,heading,'FontSize',13); axis(ax,[0 1 0 1]);
    set(ax,'XTick',0:.2:1,'YTick',0:.2:1);
    xlabel(ax,'Mean confidence'); ylabel(ax,'Observed top-label accuracy');
    if ~isempty(names)
        legendRow(page,[handles{:}],cellfun(@player,names,'UniformOutput',false),[.075+.48*(j-1) .115 .41 .045]);
    end
end
label(page,.045,.043,'Each point summarizes one nonempty confidence bin. The input table records its decision count and the overall proper scoring rules.',...
    10,'normal',[.24 .31 .34],'left');
end

function fig = hostedChart(d)
agents = {'llm','llm-memory'}; base = {'random','bayesian','qlearning','supervised','cfr'};
[fig,page] = pageFrame('Hosted LLM decisions by opponent',...
    'Bars count model-selected and fallback actions in completed matched blocks. Labels give fallbacks / total decisions.',[1220 650]);
observed = d.decisions(strcmp(d.status,'measured') & isfinite(d.decisions));
upper = max([1; observed(:)]);
for j = 1:2
    ax = chartAxes(fig,[.14+(j-1)*.48 .25 .31 .47]);
    versus = [base agents(3-j)]; n = numel(versus);
    set(ax,'YLim',[.5 n+.5],'YDir','reverse','YTick',1:n,...
        'YTickLabel',cellfun(@player,versus,'UniformOutput',false),'XGrid','on','XLim',[0 1.48*upper]);
    for i = 1:n
        k = find(strcmp(d.agent,agents{j}) & strcmp(d.opponent,versus{i}),1);
        if isempty(k) || ~strcmp(d.status{k},'measured') || ~isfinite(d.decisions(k))
            label(ax,.02*upper,i,'Pending',9,'normal',[.38 .40 .40],'left'); continue
        end
        parts = [d.model_actions(k) d.fallbacks(k)]; x = 0;
        for s = 1:numel(parts)
            if parts(s) > 0
                rectangle('Parent',ax,'Position',[x i-.21 parts(s) .42],...
                    'FaceColor',palette(s),'EdgeColor','none');
                x = x+parts(s);
            end
        end
        label(ax,x+.025*upper,i,sprintf('%s/%s',num(d.fallbacks(k)),num(d.decisions(k))),9,'normal',[.16 .21 .23],'left');
    end
    xlabel(ax,'Decisions'); title(ax,player(agents{j}),'FontSize',13);
end
label(page,.14,.115,'Model-selected actions',11,'bold',palette(1),'left');
label(page,.40,.115,'Fallback actions',11,'bold',palette(2),'left');
label(page,.045,.042,'Request retries can increase provider calls above the number of decisions. Pending pairs have no scored completed match.',...
    10,'normal',[.24 .31 .34],'left');
end

function fig = responseChart(d, situation)
keys = {'random','bayesian','qlearning','supervised','cfr','llm','llm-memory'};
actions = {'fold','call','raise'}; colors = [2 3 1];
switch situation
    case 'bet'
        heading = 'Facing an outstanding bet';
        detail = 'Includes opening blinds and responses to raises when fold, call and raise were all legal.';
    case 'raise'
        heading = 'After an opponent raises';
        detail = 'Direct replies in the same betting round, with another raise still legal.';
    case 'call'
        heading = 'After an opponent calls';
        detail = 'Direct replies in the same betting round, when checking was free and raising was legal.';
        actions{2} = 'check'; colors(2) = 4;
end
[fig,page] = pageFrame(heading,detail,[1080 610]);
ax = chartAxes(fig,[.16 .18 .74 .54]);
set(ax,'XLim',[0 109],'YLim',[.5 7.5],'YDir','reverse','YTick',1:7,...
    'YTickLabel',cellfun(@player,keys,'UniformOutput',false),'XTick',0:20:100);
xlabel(ax,'Share of eligible decisions (%)');
for i = 1:numel(keys)
    k = find(strcmp(d.agent,keys{i}) & strcmp(d.situation,situation),1);
    n = d.decisions(k); start = 0;
    for j = 1:numel(actions)
        if n == 0, break; end
        values = d.(actions{j}); width = 100*values(k)/n;
        if width > 0
            rectangle('Parent',ax,'Position',[start i-.31 width .62],...
                'FaceColor',palette(colors(j)),'EdgeColor','none');
            if width >= 8
                label(ax,start+width/2,i,sprintf('%.0f%%',width),10,'bold',[1 1 1],'center');
            end
        end
        start = start + width;
    end
    label(ax,101,i,sprintf('n = %d',n),9,'normal',[.2 .25 .27],'left');
end
for j = 1:numel(actions)
    label(page,.16+.16*(j-1),.79,upper(actions{j}),10,'bold',palette(colors(j)),'left');
end
label(page,.045,.05,'Completed automated matches only. LLM fallback actions excluded. Sample sizes count decisions.',10,'normal',[.24 .31 .34],'left');
end

function fig = extendedStandings(d)
[fig,~] = pageFrame('Extended local standings','Mean net chips per hand across opponents. Whiskers show 95% intervals.',[1050 600]);
ax = chartAxes(fig,[.17 .20 .72 .54]);
[~,order] = sort(d.chips_per_hand,'descend');
set(ax,'YDir','reverse','YTick',1:numel(order),'YLim',[.5 numel(order)+.5],...
    'YTickLabel',cellfun(@player,d.agent(order),'UniformOutput',false),'XGrid','on');
for i = 1:numel(order)
    k = order(i); color = agentColor(d.agent{k});
    line(ax,[d.ci95_low(k) d.ci95_high(k)],[i i],'Color',color,'LineWidth',2);
    plot(ax,d.chips_per_hand(k),i,'o','Color',color,'MarkerFaceColor',color);
end
xlabel(ax,'Net chips per hand');
end

function fig = extendedMatrix(d)
keys = unique(d.agent,'stable');
d.status = repmat({'measured'},size(d.agent));
d.planned_hands = d.hands;
for i = 1:numel(keys)
    d.agent{end+1} = keys{i}; d.opponent{end+1} = keys{i};
    d.status{end+1} = 'diagonal'; d.chips_per_hand(end+1) = NaN;
end
fig = matrixChart(d,keys,'Extended local head-to-head payoffs');
end
