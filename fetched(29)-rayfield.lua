-- Renzy menu branding; original remote dependencies and gameplay code retained.
if getgenv().Solance_CounterBlox_Loaded then return end
local renzyArguments=table.pack(...)
local renzyLoader=Instance.new("ScreenGui")
renzyLoader.Name="RenzyLoader"
renzyLoader.ResetOnSpawn=false
renzyLoader.IgnoreGuiInset=true
renzyLoader.DisplayOrder=10000
local renzyParent
pcall(function()if type(gethui)=="function"then renzyParent=gethui()end end)
if not renzyParent then renzyParent=game:GetService("CoreGui")end
local renzyMounted=pcall(function()renzyLoader.Parent=renzyParent end)
if not renzyMounted then renzyLoader.Parent=game:GetService("Players").LocalPlayer:WaitForChild("PlayerGui")end
local renzyStarted=os.clock()
local renzyPulse
do
    local shade=Instance.new("Frame")
    shade.Size=UDim2.fromScale(1,1)
    shade.BackgroundColor3=Color3.new(0,0,0)
    shade.BackgroundTransparency=0.4
    shade.BorderSizePixel=0
    shade.Active=true
    shade.Parent=renzyLoader
    local card=Instance.new("Frame")
    card.AnchorPoint=Vector2.new(0.5,0.5)
    card.Position=UDim2.fromScale(0.5,0.5)
    card.Size=UDim2.fromOffset(360,110)
    card.BackgroundColor3=Color3.fromRGB(15,17,21)
    card.BorderSizePixel=0
    card.Parent=shade
    local corner=Instance.new("UICorner")
    corner.CornerRadius=UDim.new(0,6)
    corner.Parent=card
    local border=Instance.new("UIStroke")
    border.Color=Color3.fromRGB(58,73,90)
    border.Thickness=1
    border.Parent=card
    local title=Instance.new("TextLabel")
    title.Size=UDim2.new(1,-24,0,60)
    title.Position=UDim2.fromOffset(12,12)
    title.BackgroundTransparency=1
    title.Text="CRACKED BY RENZY!"
    title.TextColor3=Color3.fromRGB(186,222,255)
    title.Font=Enum.Font.GothamBold
    title.TextSize=23
    title.TextScaled=false
    title.Parent=card
    local line=Instance.new("Frame")
    line.Size=UDim2.new(1,-48,0,2)
    line.Position=UDim2.fromOffset(24,84)
    line.BackgroundColor3=title.TextColor3
    line.BorderSizePixel=0
    line.Parent=card
    renzyPulse=game:GetService("TweenService"):Create(line,TweenInfo.new(0.65,Enum.EasingStyle.Sine,Enum.EasingDirection.InOut,-1,true),{BackgroundTransparency=0.8})
    renzyPulse:Play()
end
local function closeRenzyLoader()
    if renzyPulse then renzyPulse:Cancel();renzyPulse=nil end
    if renzyLoader then renzyLoader:Destroy();renzyLoader=nil end
end
local function runRecovered(...)
local v001 = { }
if getgenv().Solance_CounterBlox_Loaded then
    return
end;
getgenv().Solance_CounterBlox_Loaded = true;
local v002 = loadstring( game:HttpGet( 'https://sirius.menu/rayfield')) ()
-- Rayfield shim: the rest of the script still talks to the old Linoria-style API
-- (Toggles/Options tables, AddLeftGroupbox, AddToggle(...):AddColorPicker(...), OnUnload, Unload...)
local Toggles = Toggles or {}
local Options = Options or {}
local OptionTypes = OptionTypes or {}
local Bindings = Bindings or {}
do
    local RayfieldLib = v002
    local Flags = RayfieldLib.Flags or {}
    RayfieldLib.Flags = Flags

    local ShortNames = {
        ESP_HealthBar = 'healthbar',
        ESP_Snapline = 'snapline',
        WeaponESP_Snapline = 'snapline',
        Vector_RCSX = 'rcs x (yaw)',
        Vector_RCSY = 'rcs y (pitch)',
        Misc_NameProtectName = 'fake name'
    }
    local function Pretty( Key)
        local Out = Key:gsub( '_', ' ')
        Out = Out:gsub( '^%l', string.upper)
        return Out
    end
    local function TitleFor( Key, Text)
        if Text and Text ~= '' then
            return tostring( Text)
        end
        return ShortNames[ Key] or Pretty( Key)
    end

    -- a small object that behaves like both a Rayfield element and a Linoria flag
    local function Thing( Kind, Value, Flag)
        local T
        T = {
            Kind = Kind,
            Value = Value,
            Changed = {},
            Flag = Flag,
            Set = function( self, New)
                self.Value = New
                Flags[ self.Flag] = New
                local Callback = self.Callback
                if Callback then
                    task.spawn( Callback, New)
                end
                for v040, cb in pairs( self.Changed or {}) do
                    task.spawn( cb, New)
                end
                return self
            end,
            Get = function( self)
                return self.Value
            end,
            OnChanged = function( self, Callback)
                self.Changed = self.Changed or {}
                table.insert( self.Changed, Callback)
                return self
            end,
            SetValueChangedCallback = function( self, Callback)
                self.Changed = { Callback}
                return self
            end,
            SetValueChanged = function( self, Callback)
                self.Changed = { Callback}
                return self
            end
        }
        T.SetValue = T.Set
        T.OnChange = T.OnChanged
        return T
    end
    local function Emit( T, Value)
        if not T then
            return
        end
        T.Value = Value
        Flags[ T.Flag] = Value
        for v040, cb in pairs( T.Changed or {}) do
            task.spawn( cb, Value)
        end
    end
    local function ChoiceList( Values)
        if type( Values) == 'function' then
            Values = Values()
        end
        local List = {}
        if type( Values) == 'table' then
            for v040, v041 in pairs( Values) do
                if type( v041) == 'table' then
                    table.insert( List, tostring( v041[ 1]))
                else
                    table.insert( List, tostring( v041))
                end
            end
        end
        return List
    end
    local function DefaultChoice( Values, Value)
        local List = ChoiceList( Values)
        if type( Value) == 'number' then
            return List[ Value] or List[ 1] or ''
        end
        if type( Value) == 'table' then
            local Out = {}
            for v040, v041 in ipairs( Value) do
                Out[ v040] = tostring( v041)
            end
            if #Out == 0 then
                Out = { List[ 1] or ''}
            end
            return Out
        end
        return tostring( Value or List[ 1] or '')
    end

    -- one flag may carry a toggle plus a keybind (SyncToggleState)
    local function SyncBind( Toggle, Enabled)
        local KeyBinds = Toggle and Toggle.Bind
        if not KeyBinds then
            return
        end
        for v040, Bind in ipairs( KeyBinds) do
            if Bind.Sync then
                Bind.Sync.Value = Enabled
                Flags[ Bind.Sync.Flag] = Enabled
            end
        end
    end
    local function AttachBind( Toggle, Bind)
        Toggle.Bind = Toggle.Bind or {}
        table.insert( Toggle.Bind, Bind)
        if Bind.Sync then
            Bind.Sync.Value = Toggle.Value == true
        end
        return Bind
    end

    local GroupClass = {}
    GroupClass.__index = GroupClass
    function GroupClass.new( Box, Title)
        return setmetatable( {
            Box = Box,
            Title = tostring( Title or 'section')
        }, GroupClass)
    end
    function GroupClass:Section( Name)
        local Box = self.Box
        local Section = Box.Tab:CreateSection( Name or self.Title)
        Box.Section = Section
        return Section
    end
    function GroupClass:AddToggle( Key, Opts, Red)
        Opts = Opts or {}
        self:Section( Opts.Text or self.Title)
        local Default = Opts.Default == true
        local T = Thing( 'toggle', Default, Key)
        local Element = self.Box.Tab:CreateToggle( {
            Name = Opts.Text or self.Title,
            Flag = Key,
            CurrentValue = Default,
            Callback = function( Value)
                Emit( T, Value)
                SyncBind( T, Value)
            end
        })
        T.Element = Element
        T.Set = function( self, New)
            self.Value = New
            Flags[ self.Flag] = New
            pcall( function()
                Element:Set( New)
            end)
            local Callback = self.Callback
            if Callback then
                task.spawn( Callback, New)
            end
            for v040, cb in pairs( self.Changed or {}) do
                task.spawn( cb, New)
            end
            return self
        end
        T.SetValue = T.Set
        Toggles[ Key] = T
        OptionTypes[ Key] = 'toggle'
        return T
    end
    function GroupClass:AddToggleRed( Key, Opts)
        return self:AddToggle( Key, Opts, true)
    end
    function GroupClass:AddSlider( Key, Opts)
        Opts = Opts or {}
        self:Section( Opts.Text or self.Title)
        local Min = Opts.Min or 0
        local Max = Opts.Max or 100
        local Increment = 1
        if Opts.Rounding and Opts.Rounding > 0 then
            Increment = 1 /( 10 ^ Opts.Rounding)
        end
        local Default = Opts.Default or Min
        local T = Thing( 'slider', Default, Key)
        local Element = self.Box.Tab:CreateSlider( {
            Name = Opts.Text or self.Title,
            Flag = Key,
            Range = { Min, Max},
            Increment = Increment,
            Suffix = Opts.Suffix or '',
            CurrentValue = Default,
            Callback = function( Value)
                Emit( T, Value)
            end
        })
        T.Element = Element
        T.Set = function( self, New)
            self.Value = New
            Flags[ self.Flag] = New
            pcall( function()
                Element:Set( New)
            end)
            for v040, cb in pairs( self.Changed or {}) do
                task.spawn( cb, New)
            end
            return self
        end
        T.SetValue = T.Set
        Options[ Key] = T
        OptionTypes[ Key] = 'slider'
        return T
    end
    function GroupClass:AddDropdown( Key, Opts)
        Opts = Opts or {}
        self:Section( Opts.Text or self.Title)
        local List = ChoiceList( Opts.Values)
        local Multi = Opts.Multi == true
        local Default = DefaultChoice( Opts.Values, Opts.Default)
        if Multi then
            if type( Default) ~= 'table' then
                Default = { Default}
            end
        elseif type( Default) == 'table' then
            Default = Default[ 1] or List[ 1] or ''
        end
        local T = Thing( 'dropdown', Default, Key)
        local Element = self.Box.Tab:CreateDropdown( {
            Name = Opts.Text or self.Title,
            Flag = Key,
            Options = List,
            CurrentOption = Multi and Default or { Default},
            MultipleOptions = Multi,
            Callback = function( Value)
                if not Multi then
                    local Choice = Value
                    if type( Choice) == 'table' then
                        Choice = Choice[ 1]
                    end
                    Emit( T, Choice)
                else
                    if type( Value) == 'string' then
                        Value = { Value}
                    end
                    Emit( T, Value)
                end
            end
        })
        T.Element = Element
        T.Multi = Multi
        T.ValuesList = function( self, New)
            if New then
                List = ChoiceList( New)
                pcall( function()
                    Element:Refresh( List)
                end)
            end
            return List
        end
        T.Refresh = function( self, New)
            return self.ValuesList( self, New)
        end
        T.Set = function( self, New)
            self.Value = New
            Flags[ self.Flag] = New
            local ToSet = New
            if not Multi then
                ToSet = { New}
            elseif type( ToSet) == 'string' then
                ToSet = { New}
            end
            pcall( function()
                Element:Set( ToSet)
            end)
            for v040, cb in pairs( self.Changed or {}) do
                task.spawn( cb, New)
            end
            return self
        end
        T.SetValue = T.Set
        Options[ Key] = T
        OptionTypes[ Key] = 'dropdown'
        return T
    end
    function GroupClass:AddColorPicker( Key, Opts)
        Opts = Opts or {}
        self:Section( Opts.Title or Opts.Text or self.Title)
        local Default = Opts.Default or Opts.Color or Color3.new( 1, 1, 1)
        local T = Thing( 'colorpicker', Default, Key)
        local Element = self.Box.Tab:CreateColorPicker( {
            Name = Opts.Title or Opts.Text or self.Title,
            Flag = Key,
            Color = Default,
            Callback = function( Value)
                Emit( T, Value)
            end
        })
        T.Element = Element
        T.Set = function( self, New)
            self.Value = New
            Flags[ self.Flag] = New
            pcall( function()
                Element:Set( New)
            end)
            for v040, cb in pairs( self.Changed or {}) do
                task.spawn( cb, New)
            end
            return self
        end
        T.SetValue = T.Set
        Options[ Key] = T
        OptionTypes[ Key] = 'colorpicker'
        return T
    end
    function GroupClass:AddKeyPicker( Key, Opts)
        Opts = Opts or {}
        self:Section( Opts.Text or self.Title)
        local Default = Opts.Default or 'None'
        local T = Thing( 'keypicker', Default, Key)
        T.Mode = Opts.Mode or 'Toggle'
        T.HasToggle = Opts.SyncToggleState == true
        T.SyncKey = Key:gsub( 'Bind$', '')
        T.Mode = T.Mode
        local Element = self.Box.Tab:CreateKeybind( {
            Name = Opts.Text or self.Title,
            Flag = Key,
            CurrentKeybind = Default,
            HoldToInteract = false,
            Mode = T.Mode,
            Callback = function( Value)
                Emit( T, Value)
            end
        })
        T.Element = Element
        T.Set = function( self, New)
            self.Value = New
            Flags[ self.Flag] = New
            pcall( function()
                Element:Set( New)
            end)
            for v040, cb in pairs( self.Changed or {}) do
                task.spawn( cb, New)
            end
            return self
        end
        T.SetValue = T.Set
        Options[ Key] = T
        OptionTypes[ Key] = 'keypicker'
        Bindings[ Key] = T
        local To = Toggles[ T.SyncKey]
        if Opts.SyncToggleState and To then
            T.Sync = To
            AttachBind( To, T)
        end
        return T
    end
    function GroupClass:AddInput( Key, Opts)
        Opts = Opts or {}
        self:Section( Opts.Text or self.Title)
        local Default = Opts.Default or ''
        local T = Thing( 'input', Default, Key)
        local Element = self.Box.Tab:CreateInput( {
            Name = Opts.Text or self.Title,
            Flag = Key,
            CurrentValue = Default,
            PlaceholderText = Opts.Placeholder or '',
            RemoveTextAfterFocusLost = false,
            Callback = function( Value)
                Emit( T, Value)
            end
        })
        T.Element = Element
        T.Set = function( self, New)
            self.Value = New
            Flags[ self.Flag] = New
            pcall( function()
                Element:Set( New)
            end)
            for v040, cb in pairs( self.Changed or {}) do
                task.spawn( cb, New)
            end
            return self
        end
        T.SetValue = T.Set
        Options[ Key] = T
        OptionTypes[ Key] = 'input'
        return T
    end
    function GroupClass:AddLabel( Text)
        self:Section( tostring( Text or 'label'))
        local Label = {
            Text = Text,
            Set = function( self, NewText)
                self.Text = NewText
                return self
            end,
            SetText = function( self, NewText)
                self.Text = NewText
                return self
            end,
            Group = self
        }
        -- allows AddLabel(...):AddColorPicker(...) like Linoria
        Label.AddColorPicker = function( self, Key, Opts)
            return self.Group:AddColorPicker( Key, Opts)
        end
        function Label:Then( Callback)
            if Callback then
                Callback( self)
            end
            return self
        end
        return Label
    end
    function GroupClass:AddButton( Text, Callback)
        self:Section( tostring( Text or 'button'))
        local Element = self.Box.Tab:CreateButton( {
            Name = tostring( Text or 'button'),
            Callback = Callback or function() end
        })
        return {
            Element = Element,
            Text = Text,
            Set = function( self, NewText)
                self.Text = NewText
                return self
            end
        }
    end
    function GroupClass:AddDivider()
        return self
    end

    local TabClass = {}
    TabClass.__index = TabClass
    function TabClass.new( Tab, Name)
        return setmetatable( {
            Tab = Tab,
            Name = Name,
            Elements = {},
            Sections = {}
        }, TabClass)
    end
    function TabClass:AddLeftGroupbox( Title)
        local Group = GroupClass.new( self, Title)
        table.insert( self.Elements, Group)
        return Group
    end
    function TabClass:AddRightGroupbox( Title)
        local Group = GroupClass.new( self, Title)
        table.insert( self.Elements, Group)
        return Group
    end
    function TabClass:AddGroupbox( Title)
        return self:AddLeftGroupbox( Title)
    end
    function TabClass:AddLeftTabbox( Title)
        return self:AddLeftGroupbox( Title)
    end
    function TabClass:AddRightTabbox( Title)
        return self:AddRightGroupbox( Title)
    end

    local Wrapper = {}
    Wrapper.__index = Wrapper
    Wrapper.Unloaded = false
    Wrapper.Toggled = false
    Wrapper.SpectatorFrame = { Visible = false, Text = ''}
    Wrapper.KeybindFrame = { Visible = false}
    Wrapper.ToggleKeybind = nil
    local WatermarkVisible = false
    local WatermarkText = 'get cracked by renzy.'
    local WatermarkLabel = nil
    local WatermarkFrame = nil
    local function UpdateWatermark()
        if not WatermarkLabel then
            local Gui = Instance.new( 'ScreenGui')
            Gui.Name = 'RenzyWatermark'
            Gui.ResetOnSpawn = false
            Gui.IgnoreGuiInset = true
            Gui.DisplayOrder = 9999
            local Parent = ( gethui and gethui()) or ( syn and syn.protect_gui and CoreGui) or CoreGui
            if not pcall( function()
                Gui.Parent = Parent
            end) then
                Gui.Parent = game:GetService( 'Players').LocalPlayer:WaitForChild( 'PlayerGui')
            end
            local Card = Instance.new( 'Frame')
            Card.AnchorPoint = Vector2.new( 0, 0)
            Card.Position = UDim2.new( 0, 10, 0, 10)
            Card.Size = UDim2.fromOffset( 250, 26)
            Card.BackgroundColor3 = Color3.fromRGB( 15, 17, 21)
            Card.BackgroundTransparency = 0.15
            Card.BorderSizePixel = 0
            Card.Parent = Gui
            local Corner = Instance.new( 'UICorner')
            Corner.CornerRadius = UDim.new( 0, 5)
            Corner.Parent = Card
            local Stroke = Instance.new( 'UIStroke')
            Stroke.Color = Color3.fromRGB( 58, 73, 90)
            Stroke.Thickness = 1
            Stroke.Parent = Card
            local Text = Instance.new( 'TextLabel')
            Text.Size = UDim2.new( 1, -12, 1, 0)
            Text.Position = UDim2.fromOffset( 6, 0)
            Text.BackgroundTransparency = 1
            Text.Font = Enum.Font.GothamMedium
            Text.TextSize = 13
            Text.TextColor3 = Color3.fromRGB( 186, 222, 255)
            Text.TextXAlignment = Enum.TextXAlignment.Left
            Text.Parent = Card
            WatermarkLabel = Text
            WatermarkFrame = Card
            Wrapper.WatermarkGui = Gui
        end
        WatermarkLabel.Text = WatermarkText
        WatermarkLabel.Visible = WatermarkVisible
        if WatermarkFrame then
            WatermarkFrame.Visible = WatermarkVisible
        end
    end
    local function MakeBindPanel()
        if Wrapper.BindGui then
            return
        end
        local Gui = Instance.new( 'ScreenGui')
        Gui.Name = 'RenzyKeybinds'
        Gui.ResetOnSpawn = false
        Gui.IgnoreGuiInset = true
        Gui.DisplayOrder = 9999
        local Parent = ( gethui and gethui()) or CoreGui
        if not pcall( function()
            Gui.Parent = Parent
        end) then
            Gui.Parent = game:GetService( 'Players').LocalPlayer:WaitForChild( 'PlayerGui')
        end
        local List = Instance.new( 'Frame')
        List.AnchorPoint = Vector2.new( 1, 0)
        List.Position = UDim2.new( 1, -10, 0, 10)
        List.Size = UDim2.fromOffset( 200, 20)
        List.BackgroundColor3 = Color3.fromRGB( 15, 17, 21)
        List.BackgroundTransparency = 0.15
        List.BorderSizePixel = 0
        List.Parent = Gui
        local Corner = Instance.new( 'UICorner')
        Corner.CornerRadius = UDim.new( 0, 5)
        Corner.Parent = List
        local Layout = Instance.new( 'UIListLayout')
        Layout.SortOrder = Enum.SortOrder.LayoutOrder
        Layout.Padding = UDim.new( 0, 0)
        Layout.Parent = List
        Wrapper.BindGui = Gui
        Wrapper.BindList = List
        Wrapper.BindLines = {}
    end
    local function RefreshBindPanel()
        if not Wrapper.BindList then
            return
        end
        local Lines = Wrapper.BindLines
        local Index = 0
        for v040, Bind in pairs( Bindings) do
            local Key = Bind.Value
            if Key and Key ~= 'None' and Key ~= '' and not Bind.NoUI then
                Index = Index + 1
                local Line = Lines[ Index]
                if not Line then
                    Line = Instance.new( 'TextLabel')
                    Line.Parent = Wrapper.BindList
                    Line.BackgroundTransparency = 1
                    Line.Size = UDim2.new( 1, -12, 0, 20)
                    Line.Position = UDim2.fromOffset( 6, 4)
                    Line.Font = Enum.Font.GothamMedium
                    Line.TextSize = 13
                    Line.TextColor3 = Color3.fromRGB( 186, 222, 255)
                    Line.TextXAlignment = Enum.TextXAlignment.Left
                    Lines[ Index] = Line
                end
                Line.Visible = true
                Line.Text = tostring( Bind.Name or v040) .. '  [' .. tostring( Key) .. ']'
            end
        end
        for v041 = Index + 1, #Lines do
            Lines[ v041].Visible = false
        end
        Wrapper.BindList.Size = UDim2.fromOffset( 200, 12 + math.max( Index, 0) * 20)
        Wrapper.BindList.Visible = Wrapper.KeybindFrame.Visible == true
    end

    local WindowClass = {}
    WindowClass.__index = WindowClass
    function Wrapper:CreateWindow( Opts)
        Opts = Opts or {}
        local Window = RayfieldLib:CreateWindow( {
            Name = tostring( Opts.Title or 'menu'),
            LoadingTitle = tostring( Opts.Title or 'menu'),
            ToggleKeybind = Opts.ToggleKeybind or 'RightShift',
            ProximityPrompt = false,
            Theme = 'Dark',
            Center = Opts.Center ~= false,
            AutoShow = true
        })
        Wrapper.Window = Window
        local Win = setmetatable( {}, WindowClass)
        Wrapper.WindowApi = Win
        Win.Window = Window
        Win.TabObjects = {}
        function Win:CreateTab( Name)
            local Tab = Window:CreateTab( tostring( Name or 'tab'))
            local Box = TabClass.new( Tab, tostring( Name or 'tab'))
            table.insert( self.TabObjects, Box)
            return Box
        end
        Win.AddTab = Win.CreateTab
        function Win:SetWatermarkVisibility( Visible)
            WatermarkVisible = Visible == true
            UpdateWatermark()
        end
        function Win:SetWatermark( Text)
            WatermarkText = tostring( Text or '')
            UpdateWatermark()
        end
        function Win:SetWatermarkText( Text)
            return self:SetWatermark( Text)
        end
        function Win:SetChangelog( ...)
            return
        end
        function Win:UpdateWelcomeName( ...)
            return
        end
        function Win:OnUnload( Callback)
            Wrapper.UnloadCallback = Callback
        end
        function Win:Unload()
            Wrapper:Unload()
        end
        function Win:Notify( ...)
            return
        end
        function Win:UpdateSpectators( ...)
            return
        end
        function Win:SetToggleKey( Key)
            Wrapper.ToggleKey = Key
        end
        function Win:Toggle( ...)
            pcall( function()
                Window:Toggle()
            end)
        end
        return Win
    end
    function Wrapper:Notify( ...)
        return
    end
    function Wrapper:NotifyMid( ...)
        return
    end
    function Wrapper:NotifyError( ...)
        return
    end
    function Wrapper:SetWatermarkVisibility( Visible)
        if self.WindowApi then
            self.WindowApi:SetWatermarkVisibility( Visible)
        end
    end
    function Wrapper:SetWatermark( Text)
        if self.WindowApi then
            self.WindowApi:SetWatermark( Text)
        end
    end
    function Wrapper:SetChangelog( ...)
        return
    end
    function Wrapper:SetLibrary( ...)
        return
    end
    function Wrapper:SetFolder( ...)
        return
    end
    function Wrapper:IgnoreThemeSettings( ...)
        return
    end
    function Wrapper:SetIgnoreIndexes( ...)
        return
    end
    function Wrapper:BuildConfigSection( ...)
        return
    end
    function Wrapper:ApplyToTab( ...)
        return
    end
    function Wrapper:UpdateWelcomeName( ...)
        return
    end
    function Wrapper:UpdateSpectators( ...)
        return
    end
    function Wrapper:OnUnload( Callback)
        self.UnloadCallback = Callback
    end
    function Wrapper:Unload()
        if self.Unloaded then
            return
        end
        self.Unloaded = true
        if self.UnloadCallback then
            pcall( self.UnloadCallback)
        end
        pcall( function()
            Window:Destroy()
        end)
        if self.WatermarkGui then
            pcall( function()
                self.WatermarkGui:Destroy()
            end)
        end
        if self.BindGui then
            pcall( function()
                self.BindGui:Destroy()
            end)
        end
    end
    v002 = Wrapper
end
if game.PlaceId ~= 0x11f94c67 - 0x3b5 then
    if v002 and v002.NotifyError then
        pcall( function()
            v002:NotifyError( "wrong game, join counter blox", 10)
        end)
    elseif v002 and v002.NotifyMid then
        pcall( function()
            v002:NotifyMid( "wrong game, join counter blox", 10)
        end)
    end;
    task.delay( 4, function()
        pcall( function()
            v002:Unload()
        end)
    end) getgenv().Solance_CounterBlox_Loaded = nil;
    return
end;
local v003 = loadstring( game:HttpGet( "https://kgcpzexkgrdsvupaxpmv.supabase.co/functions/v1/smart-action?script=thememanager"
))()
local v004 = loadstring( game:HttpGet( "https://kgcpzexkgrdsvupaxpmv.supabase.co/functions/v1/smart-action?script=savemanager"
))()
local function v005( v006, v007)
    local v008, v009, v010 = v007.X / 2, v007.Y / 2, v007.Z / 2;
    return {
        v006 * CFrame.new( - v008, - v009, - v010),
        v006 * CFrame.new( v008, - v009, - v010),
        v006 * CFrame.new( v008, v009, - v010),
        v006 * CFrame.new( - v008, v009, - v010),
        v006 * CFrame.new( - v008, - v009, v010),
        v006 * CFrame.new( v008, - v009, v010),
        v006 * CFrame.new( v008, v009, v010),
        v006 * CFrame.new( - v008, v009, v010)
    }
end;
local v011 = v002:CreateWindow( {
    Title = "get cracked by renzy.",
    Center = true,
    AutoShow = true,
    TabPadding = 8,
    MenuFadeTime = 0.2
})
local v012 = {
    visuals = v011:AddTab( 'visuals'),
    legit = v011:AddTab( 'legit'),
    misc = v011:AddTab( 'misc'),
    skins = v011:AddTab( 'skins'),
    [ 'ui settings'] = v011:AddTab( 'ui settings')
}
local v013 = game:GetService( "ReplicatedStorage"):WaitForChild( "Events"):WaitForChild( "PlantC4")
local v014 = game:GetService( "ReplicatedStorage"):WaitForChild( "Events"):WaitForChild( "ThrowGrenade")
local v015, v016 = false, false;
local v017 = nil;
local v018 = nil;
local v019 = {
    [ "Head"] = 4,
    [ "UpperTorso"] = 1,
    [ "LowerTorso"] = 1.25,
    [ "LeftUpperArm"] = 1,
    [ "LeftLowerArm"] = 1,
    [ "LeftHand"] = 1,
    [ "RightUpperArm"] = 1,
    [ "RightLowerArm"] = 1,
    [ "RightHand"] = 1,
    [ "LeftUpperLeg"] = 0.75,
    [ "LeftLowerLeg"] = 0.75,
    [ "LeftFoot"] = 0.75,
    [ "RightUpperLeg"] = 0.75,
    [ "RightLowerLeg"] = 0.75,
    [ "RightFoot"] = 0.75
}
local function v020( v021, v022, v023, v024, v025)
    local v026 = v021.DMG.Value;
    local v027 = v019[ v022] or 1;
    local v028 = v026 * v027;
    if v025 then
        if string.find( v022, "Head") then
            v028 = v028 /( 0x316 - 0x2b2) * v021.ArmorPenetration.Value
        else
            v028 = v028 /( 0x169 - 0x105) * v021.ArmorPenetration.Value
        end
    end;
    local v029 =( v023 - v024).Magnitude;
    local v030 = v021.RangeModifier.Value /( 0x10f - 0xab) v028 = v028 * v030 ^( v029 /( 0x32a - 0x136))
    return v028
end;
local function v031( v021, v032, v033, v023, v034)
    if not v032.Character then
        return false, nil
    end;
    local v035 = v032.Character:FindFirstChild( v033)
    if not v035 then
        return false, nil
    end;
    local v025 = v032.Character:FindFirstChild( "Kevlar") ~= nil;
    local v028 = v020( v021, v033, v023, v035.Position, v025)
    if v028 >= v034 then
        return true, v035
    end;
    return false, nil
end;
local function v036()
    local v037 = { }
    local v038 = game:GetService( "Players").LocalPlayer;
    local v039 = workspace.CurrentCamera;
    for v040, v041 in pairs( game:GetService( "Players"):GetPlayers()) do
        if v041 ~= v038 then
            if not v041.Character and v041:FindFirstChild( "CameraCF") and( v041.CameraCF.Value.Position - v039.CFrame.p).Magnitude < 10 then
                table.insert( v037, v041.Name)
            end
        end
    end;
    return v037
end;
local function v042()
    local v043 = game:GetService( "ReplicatedStorage"):FindFirstChild( "Weapons")
    if v017 then
        v017:Disconnect() v017 = nil;
        return
    end;
    local v038 = game:GetService( "Players").LocalPlayer;
    if v038.Character then
        v017 = game:GetService( "RunService").RenderStepped:Connect( function()
            pcall( function()
                v014:FireServer( v043[ "Molotov"].Model, nil, 0x186 - 0x16d, 0x143 - 0x120, Vector3.new( 0, -( 0x443 - 0x3df), 0), nil, nil) v014
                :FireServer( v043[ "HE Grenade"].Model, nil, 0x32b - 0x312, 0x206 - 0x1e3, Vector3.new( 0, -( 0x2f1 - 0x28d), 0), nil, nil) v014
                :FireServer( v043[ "Decoy Grenade"].Model, nil, 0x228 - 0x20f, 0x3ec - 0x3c9, Vector3.new( 0, -( 0x1d9 - 0x175), 0), nil, nil)
                v014:FireServer( v043[ "Smoke Grenade"].Model, nil, 0x1b3 - 0x19a, 0x331 - 0x30e, Vector3.new( 0, -( 0xe6 - 0x82), 0), nil, nil
                ) v014:FireServer( v043[ "Flashbang"].Model, nil, 0x3c3 - 0x3aa, 0x2b8 - 0x295, Vector3.new( 0, -( 0x340 - 0x2dc), 0), nil, nil
                )
            end)
        end)
    end
end;
local v044 = v012.visuals:AddLeftGroupbox( 'players') v044:AddToggle( 'ESP_Enabled', {
    Text = 'enabled',
    Default = false,
    Tooltip = 'enable esp'
}) v044:AddToggle( 'ESP_Boxes', {
    Text = '2dbox',
    Default = false,
    Tooltip = 'draw 2d boxes'
}):AddColorPicker( 'ESP_BoxesColor', {
    Default = Color3.new( 1, 1, 1),
    Title = '2dbox color'
}) v044:AddToggle( 'ESP_HealthBar', {
    Text = 'healthbar',
    Default = false,
    Tooltip = 'draw health bars'
}):AddColorPicker( 'ESP_HealthGradientLow', {
    Default = Color3.fromRGB( 0x159 - 0x5a, 0, 0),
    Title = 'hp gradient low'
}):AddColorPicker( 'ESP_HealthGradientHigh', {
    Default = Color3.fromRGB( 0, 0x1af - 0xb0, 0),
    Title = 'hp gradient high'
}) v044:AddToggle( 'ESP_Skeleton', {
    Text = 'skeleton',
    Default = false,
    Tooltip = 'draw skeleton'
}):AddColorPicker( 'ESP_SkeletonColor', {
    Default = Color3.new( 1, 1, 1),
    Title = 'skeleton color'
}) v044:AddToggle( 'ESP_Chams', {
    Text = 'chams',
    Default = false,
    Tooltip = 'draw full model chams'
}):AddColorPicker( 'ESP_ChamsColor', {
    Default = Color3.new( 1, 0, 0),
    Title = 'chams color'
}) v044:AddToggle( 'ESP_Nickname', {
    Text = 'nickname',
    Default = false,
    Tooltip = 'draw nickname'
}):AddColorPicker( 'ESP_NicknameColor', {
    Default = Color3.new( 1, 1, 1),
    Title = 'nickname color'
}) v044:AddToggle( 'ESP_Distance', {
    Text = 'distance',
    Default = false,
    Tooltip = 'draw distance'
}):AddColorPicker( 'ESP_DistanceColor', {
    Default = Color3.new( 1, 1, 1),
    Title = 'distance color'
}) v044:AddToggle( 'ESP_Weapon', {
    Text = 'weapon',
    Default = false,
    Tooltip = 'draw weapon'
}):AddColorPicker( 'ESP_WeaponColor', {
    Default = Color3.new( 1, 1, 1),
    Title = 'weapon color'
}) v044:AddToggle( 'ESP_Snapline', {
    Text = 'snapline',
    Default = false,
    Tooltip = 'line from your torso to enemy torso'
}):AddColorPicker( 'ESP_SnaplineColor', {
    Default = Color3.fromRGB( 0x128 - 0x29, 0x260 - 0x161, 0x3f4 - 0x2f5),
    Title = 'snapline color'
}) v044:AddDropdown( 'Chams_MaterialVisible', {
    Text = 'visible material',
    Default = 1,
    Values = {
        'flat',
        'neon',
        'forcefield'
    }
}) v044:AddDropdown( 'Chams_MaterialInvisible', {
    Text = 'invisible material',
    Default = 2,
    Values = {
        'flat',
        'neon',
        'forcefield'
    }
})
local v045 = v012.visuals:AddLeftGroupbox( 'settings') v045:AddToggle( 'ESP_IgnoreTeam', {
    Text = 'ignore team',
    Default = false,
    Tooltip = 'hide teammates from esp'
}) v045:AddToggle( 'ESP_IgnoreDead', {
    Text = 'ignore dead',
    Default = true,
    Tooltip = 'hide dead players from esp'
}) v045:AddToggle( 'ESP_VisibleOnly', {
    Text = 'visible only',
    Default = false,
    Tooltip = 'only show visible players'
})
local v046 = v012.visuals:AddLeftGroupbox( 'self visuals') v046:AddToggle( 'Self_Chams', {
    Text = 'enabled',
    Default = false,
    Tooltip = 'apply material + color to your own character'
}):AddColorPicker( 'Self_ChamsColor', {
    Default = Color3.fromRGB( 0x3e9 - 0x33f, 0, 0x19a - 0x9b),
    Title = 'self color'
}) v046:AddDropdown( 'Self_Material', {
    Text = 'material',
    Default = 'neon',
    Values = {
        'neon',
        'forcefield',
        'flat'
    }
}) v046:AddToggle( 'Self_AngelWings', {
    Text = 'angel wings',
    Default = false,
    Tooltip = 'adds custom angel wings to your character locally'
})
local v047 = v012.visuals:AddRightGroupbox( 'weapon esp') v047:AddToggle( 'WeaponESP_Enabled', {
    Text = 'enabled',
    Default = false,
    Tooltip = 'enable dropped weapon esp'
}) v047:AddToggle( 'WeaponESP_3DBox', {
    Text = '3dbox',
    Default = false
}):AddColorPicker( 'WeaponESP_3DBoxColor', {
    Default = Color3.new( 1, 1, 1)
}) v047:AddToggle( 'WeaponESP_Name', {
    Text = 'name',
    Default = false
}):AddColorPicker( 'WeaponESP_NameColor', {
    Default = Color3.new( 1, 1, 1)
}) v047:AddToggle( 'WeaponESP_Distance', {
    Text = 'distance',
    Default = false
}):AddColorPicker( 'WeaponESP_DistanceColor', {
    Default = Color3.new( 1, 1, 1)
}) v047:AddToggle( 'WeaponESP_Ammo', {
    Text = 'ammo',
    Default = false
}):AddColorPicker( 'WeaponESP_AmmoColor', {
    Default = Color3.new( 1, 1, 1)
}) v047:AddToggle( 'WeaponESP_Snapline', {
    Text = 'snapline',
    Default = false,
    Tooltip = 'line from your torso to dropped weapon'
}):AddColorPicker( 'WeaponESP_SnaplineColor', {
    Default = Color3.fromRGB( 0x267 - 0x168, 0x302 - 0x203, 0x2ca - 0x1cb),
    Title = 'weapon snapline color'
})
local v048 = v012.visuals:AddRightGroupbox( 'bomb') v048:AddToggle( 'BombESP_Enabled', {
    Text = 'enabled',
    Default = false,
    Tooltip = 'enable bomb esp'
}) v048:AddToggle( 'BombESP_Tracer', {
    Text = 'tracer',
    Default = false
}):AddColorPicker( 'BombESP_TracerColor', {
    Default = Color3.fromRGB( 0x1b0 - 0xb1, 0, 0)
}) v048:AddToggle( 'BombESP_Name', {
    Text = 'name plant',
    Default = false
}):AddColorPicker( 'BombESP_NameColor', {
    Default = Color3.fromRGB( 0x469 - 0x36a, 0, 0)
}) v048:AddToggle( 'BombESP_Notification', {
    Text = 'notification',
    Default = false,
    Tooltip = 'notify when bomb is planted'
})
local v049 = v012.visuals:AddRightGroupbox( 'visualize backtrack') v049:AddToggle( 'Vis_Backtrack', {
    Text = 'show backtrack',
    Default = false
}):AddColorPicker( 'Vis_BacktrackColor', {
    Default = Color3.fromRGB( 0, 0x2c7 - 0x231, 0x3c4 - 0x2c5)
}) v049:AddDropdown( 'Vis_BacktrackMaterial', {
    Text = 'material',
    Default = 1,
    Values = {
        'neon',
        'flat',
        'forcefield'
    }
}) v049:AddSlider( 'Vis_BacktrackTime', {
    Text = 'backtrack time',
    Default = 0x32f - 0x267,
    Min = 0xb0 - 0x7e,
    Max = 0x4d1 - 0x341,
    Rounding = 0,
    Compact = true,
    Suffix = 'ms'
})
local v050 = v012.legit:AddLeftGroupbox( 'vector aimbot') v050:AddToggle( 'Vector_Enabled', {
    Text = 'enabled',
    Default = false,
    Tooltip = 'enable vector aimbot'
}):AddKeyPicker( 'Vector_EnabledBind', {
    Default = 'None',
    SyncToggleState = true,
    Mode = 'Toggle',
    Text = 'vector aimbot bind'
}) v050:AddToggle( 'Vector_UseBind', {
    Text = 'use bind',
    Default = true,
    Tooltip = 'aim only when holding bind'
}) v050:AddToggle( 'Vector_ShowFOV', {
    Text = 'show fov',
    Default = false,
    Tooltip = 'draw fov circle'
}):AddColorPicker( 'Vector_FOVColor', {
    Default = Color3.fromRGB( 0x1c3 - 0xc4, 0x2fd - 0x1fe, 0x302 - 0x203),
    Title = 'fov color'
}) v050:AddToggle( 'Vector_Wallcheck', {
    Text = 'wallcheck',
    Default = false,
    Tooltip = 'only aim at visible targets'
}) v050:AddSlider( 'Vector_FOV', {
    Text = 'fov',
    Default = 0x292 - 0x21a,
    Min = 10,
    Max = 0x1fc - 0x8,
    Rounding = 0,
    Compact = true
}) v050:AddSlider( 'Vector_Smoothness', {
    Text = 'smoothness',
    Default = 5,
    Min = 1,
    Max = 0x294 - 0x280,
    Rounding = 1,
    Compact = true
})
local v051 = v012.legit:AddLeftGroupbox( 'targeting') v051:AddDropdown( 'Vector_Hitbox', {
    Text = 'hitboxes',
    Default = {
        'Head'
    },
    Values = {
        'Head',
        'UpperTorso',
        'LowerTorso',
        'HumanoidRootPart'
    },
    Multi = true,
    Tooltip = 'select allowable target bones'
}) v051:AddDropdown( 'Vector_TargetMethod', {
    Text = 'target method',
    Default = 1,
    Values = {
        'nearest to crosshair',
        'random from hitboxes',
        'first from hitboxes'
    }
})
local v052 = v012.legit:AddLeftGroupbox( 'humanization') v052:AddSlider( 'Vector_KillDelay', {
    Text = 'kill delay',
    Default = 0,
    Min = 0,
    Max = 0x52a - 0x142,
    Rounding = 0,
    Compact = true,
    Suffix = 'ms'
})
local v053 = v012.legit:AddRightGroupbox( 'curve aiming') v053:AddToggle( 'Vector_CurveEnabled', {
    Text = 'enabled',
    Default = false,
    Tooltip = 'uses bezier curves to simulate human aim'
}) v053:AddSlider( 'Vector_CurveIntensity', {
    Text = 'curve intensity',
    Default = 5,
    Min = 1,
    Max = 0xd7 - 0xc3,
    Rounding = 1,
    Compact = true
})
local v054 = v012.legit:AddRightGroupbox( 'recoil control') v054:AddToggle( 'Vector_RCSEnabled', {
    Text = 'enabled',
    Default = false,
    Tooltip = 'pulls crosshair down when aiming and shooting'
}) v054:AddSlider( 'Vector_RCSX', {
    Text = 'rcs x (yaw)',
    Default = 0x3d1 - 0x36d,
    Min = 0,
    Max = 0x2f8 - 0x230,
    Rounding = 0,
    Compact = true,
    Suffix = '%'
}) v054:AddSlider( 'Vector_RCSY', {
    Text = 'rcs y (pitch)',
    Default = 0x37d - 0x319,
    Min = 0,
    Max = 0x2ff - 0x237,
    Rounding = 0,
    Compact = true,
    Suffix = '%'
}) v054:AddSlider( 'Vector_RCSSmoothness', {
    Text = 'rcs smoothness',
    Default = 5,
    Min = 1,
    Max = 0x1c6 - 0x1b2,
    Rounding = 1,
    Compact = true
})
local v055 = v012.misc:AddLeftGroupbox( 'movement') v055:AddToggle( 'Misc_Noclip', {
    Text = 'noclip',
    Default = false
}):AddKeyPicker( 'Misc_NoclipBind', {
    Default = 'None',
    SyncToggleState = true,
    Mode = 'Toggle',
    Text = 'noclip bind'
}) v055:AddSlider( 'Misc_NoclipSpeed', {
    Text = 'noclip speed',
    Default = 0x132 - 0x100,
    Min = 10,
    Max = 0x3fa - 0x332,
    Rounding = 0,
    Compact = true
}) v055:AddToggle( 'Misc_SpeedHack', {
    Text = 'speed hack',
    Default = false
}):AddKeyPicker( 'Misc_SpeedHackBind', {
    Default = 'None',
    SyncToggleState = true,
    Mode = 'Toggle',
    Text = 'speed hack bind'
}) v055:AddSlider( 'Misc_SpeedValue', {
    Text = 'speed',
    Default = 0x3aa - 0x38c,
    Min = 10,
    Max = 0x30e - 0x278,
    Rounding = 0,
    Compact = true
}) v055:AddDropdown( 'Misc_SpeedType', {
    Text = 'type',
    Default = 1,
    Values = {
        'velocity',
        'cframe'
    }
}) v055:AddToggle( 'Misc_InfiniteCrouch', {
    Text = 'infinite crouch',
    Default = false
})
local v056 = v012.misc:AddLeftGroupbox( 'exploits') v056:AddToggleRed( 'Misc_CrashServer', {
    Text = 'crash server',
    Default = false
}) Toggles.Misc_CrashServer:OnChanged( function()
    if Toggles.Misc_CrashServer.Value then
        if not v017 and v042 then
            v042()
        end
    else
        if v017 then
            v017:Disconnect() v017 = nil
        end
    end
end) v056:AddToggle( 'Misc_FOVChanger', {
    Text = 'fov changer',
    Default = false
}):AddKeyPicker( 'Misc_FOVChangerBind', {
    Default = 'None',
    SyncToggleState = true,
    Mode = 'Toggle',
    Text = 'fov changer'
}) v056:AddSlider( 'Misc_FOVValue', {
    Text = 'fov value',
    Default = 0x344 - 0x2ea,
    Min = 10,
    Max = 0x14c - 0xb6,
    Rounding = 0,
    Compact = true
}) v056:AddToggle( 'Misc_IgnoreKillers', {
    Text = 'ignore killers',
    Default = false,
    Tooltip = 'disables kill parts (CanTouch/CanCollide = false)'
})
local v057 = v012.misc:AddLeftGroupbox( 'server') v057:AddButton( 'rejoin server', function()
    local v058 = game:GetService( 'TeleportService') v058:Teleport( game.PlaceId, LocalPlayer)
end) v057:AddButton( 'join new server', function()
    local v058 = game:GetService( 'TeleportService')
    local v059 = game:GetService( 'HttpService')
    local v060 = v059:JSONDecode( game:HttpGet( 'https://games.roblox.com/v1/games/' ..game.PlaceId ..'/servers/Public?sortOrder=Asc&limit=100'
    ))
    for v040, v061 in pairs( v060.data or { }) do
        if v061.playing < v061.maxPlayers and v061.id ~= game.JobId then
            v058:TeleportToPlaceInstance( game.PlaceId, v061.id, LocalPlayer) break
        end
    end
end)
local v062 = v012.visuals:AddRightGroupbox( 'ambience') v062:AddToggle( 'Ambience_Enabled', {
    Text = 'enabled',
    Default = false
}):AddKeyPicker( 'Ambience_EnabledBind', {
    Default = 'None',
    SyncToggleState = true,
    Mode = 'Toggle',
    Text = 'ambience'
}) v062:AddToggle( 'Ambience_GlobalShadows', {
    Text = 'global shadows',
    Default = true
}) v062:AddSlider( 'Ambience_ClockTime', {
    Text = 'time of day',
    Default = 0x1bd - 0x1af,
    Min = 0,
    Max = 0x81 - 0x69,
    Rounding = 1,
    Compact = true
}) v062:AddSlider( 'Ambience_Brightness', {
    Text = 'brightness',
    Default = 2,
    Min = 0,
    Max = 10,
    Rounding = 1,
    Compact = true
}) v062:AddLabel( 'ambient color'):AddColorPicker( 'Ambience_AmbientColor', {
    Default = Color3.fromRGB( 0xae - 0x2f, 0x2d0 - 0x251, 0xe9 - 0x6a),
    Title = 'ambient color'
}) v062:AddLabel( 'outdoor ambient color'):AddColorPicker( 'Ambience_OutdoorAmbientColor', {
    Default = Color3.fromRGB( 0x34e - 0x2cf, 0x2c3 - 0x244, 0x462 - 0x3e3),
    Title = 'outdoor ambient color'
}) v062:AddLabel( 'color shift top'):AddColorPicker( 'Ambience_ColorShift_Top', {
    Default = Color3.fromRGB( 0, 0, 0),
    Title = 'color shift top'
}) v062:AddLabel( 'color shift bottom'):AddColorPicker( 'Ambience_ColorShift_Bottom', {
    Default = Color3.fromRGB( 0, 0, 0),
    Title = 'color shift bottom'
}) v062:AddSlider( 'Ambience_FogStart', {
    Text = 'fog start',
    Default = 0,
    Min = 0,
    Max = 0x29d1 - 0x2c1,
    Rounding = 0,
    Compact = true
}) v062:AddSlider( 'Ambience_FogEnd', {
    Text = 'fog end',
    Default = 0x2986 - 0x276,
    Min = 0,
    Max = 0x2a11 - 0x301,
    Rounding = 0,
    Compact = true
}) v062:AddLabel( 'fog color'):AddColorPicker( 'Ambience_FogColor', {
    Default = Color3.fromRGB( 0x284 - 0x1c4, 0x2db - 0x21b, 0x3dc - 0x31c),
    Title = 'fog color'
})
local v063 = v012.misc:AddRightGroupbox( 'name protect') v063:AddToggle( 'Misc_NameProtectEnabled', {
    Text = 'enabled',
    Default = false
}) v063:AddInput( 'Misc_NameProtectName', {
    Default = 'FakeName',
    Numeric = false,
    Finished = false,
    Text = 'custom name',
    Placeholder = 'Enter fake name'
})
local v064 = v012.misc:AddRightGroupbox( 'remove effects') v064:AddToggle( 'Misc_RemoveFlash', {
    Text = 'remove flash',
    Default = false
}) v064:AddToggle( 'Misc_RemoveSmoke', {
    Text = 'remove smoke',
    Default = false
}) v064:AddToggle( 'Misc_RemoveBulletHoles', {
    Text = 'remove bullet holes',
    Default = false
}) v064:AddToggle( 'Misc_RemoveBlood', {
    Text = 'remove blood',
    Default = false
})
local v065 = v012.misc:AddRightGroupbox( 'spectators') v065:AddToggle( 'Misc_ShowSpectators', {
    Text = 'show spectators',
    Default = false
}):OnChanged( function()
    if Toggles.Misc_ShowSpectators.Value then
        if v002.SpectatorFrame then
            v002.SpectatorFrame.Visible = true
        end;
        if not v018 then
            v018 = task.spawn( function()
                while task.wait( 0.5) do
                    if v002.Unloaded or not Toggles.Misc_ShowSpectators.Value then
                        break
                    end;
                    local v066 = v036()
                    if v002.UpdateSpectators then
                        v002:UpdateSpectators( v066)
                    end
                end;
                v018 = nil
            end)
        end
    else
        if v002.SpectatorFrame then
            v002.SpectatorFrame.Visible = false
        end
    end
end)
local v067 = v012.misc:AddRightGroupbox( 'crosshair') v067:AddToggle( 'CH_Enabled', {
    Text = 'enabled',
    Default = false
}):AddColorPicker( 'CH_Color1', {
    Default = Color3.new( 1, 1, 1),
    Title = 'gradient color 1'
}):AddColorPicker( 'CH_Color2', {
    Default = Color3.new( 1, 1, 1),
    Title = 'gradient color 2'
}):AddColorPicker( 'CH_Color3', {
    Default = Color3.new( 1, 1, 1),
    Title = 'gradient color 3'
}) v067:AddToggle( 'CH_OnTargets', {
    Text = 'on targets',
    Default = false,
    Tooltip = 'crosshair follows aimbot target position'
}) v067:AddSlider( 'CH_AnimSpeed', {
    Text = 'animation speed',
    Default = 1,
    Min = 0,
    Max = 5,
    Rounding = 1,
    Compact = true
})
local v068 = v012.misc:AddRightGroupbox( 'debug') v068:AddToggle( 'Debug_RageBot', {
    Text = 'debug ragebot',
    Default = false
}) v068:AddToggle( 'Debug_ManualAA', {
    Text = 'current manual',
    Default = false
}):AddColorPicker( 'Debug_ManualActiveColor', {
    Default = Color3.fromRGB( 0x14d - 0xa3, 0, 0x1f9 - 0xfa),
    Title = 'active color'
})
local v069 = v012.misc:AddRightGroupbox( 'teleports') v069:AddDropdown( 'Misc_WaypointTP', {
    Text = 'waypoint tp',
    Default = 1,
    Values = {
        '-',
        'Spawn T',
        'Spawn CT',
        'Bombsite A',
        'Bombsite B'
    }
}):OnChanged( function()
    local v070 = Options.Misc_WaypointTP.Value;
    local v038 = game:GetService( "Players").LocalPlayer;
    if v070 == "-" or not v038.Character or not v038.Character:FindFirstChild( "HumanoidRootPart") then
        return
    end;
    pcall( function()
        if v070 == "Spawn T" then
            v038.Character.HumanoidRootPart.CFrame = CFrame.new( workspace.Map.SpawnPoints[ "BuyArea"].Position + Vector3.new( 0, 3, 0))
        elseif v070 == "Spawn CT" then
            v038.Character.HumanoidRootPart.CFrame = CFrame.new( workspace.Map.SpawnPoints[ "BuyArea2"].Position + Vector3.new( 0, 3, 0))
        elseif v070 == "Bombsite A" then
            v038.Character.HumanoidRootPart.CFrame = CFrame.new( workspace.Map.SpawnPoints[ "C4Plant2"].Position + Vector3.new( 0, 3, 0))
        elseif v070 == "Bombsite B" then
            v038.Character.HumanoidRootPart.CFrame = CFrame.new( workspace.Map.SpawnPoints[ "C4Plant"].Position + Vector3.new( 0, 3, 0))
        end;
        Options.Misc_WaypointTP:SetValue( "-")
    end)
end)
local v071 = game:GetService( "RunService").RenderStepped:Connect( function()
    if v002.Unloaded then
        return
    end;
    local v038 = game:GetService( "Players").LocalPlayer;
    if Toggles.Misc_RemoveFlash and Toggles.Misc_RemoveFlash.Value then
        local v072 = v038.PlayerGui:FindFirstChild( "Blnd")
        if v072 then
            v072.Enabled = false
        end
    else
        local v072 = v038.PlayerGui:FindFirstChild( "Blnd")
        if v072 then
            v072.Enabled = true
        end
    end;
    if Toggles.Misc_RemoveSmoke and Toggles.Misc_RemoveSmoke.Value then
        pcall( function()
            for v040, v041 in pairs( workspace.Ray_Ignore.Smokes:GetChildren()) do
                if v041.Name == "Smoke" then
                    v041:Destroy()
                end
            end
        end)
    end;
    if Toggles.Misc_RemoveBulletHoles and Toggles.Misc_RemoveBulletHoles.Value then
        pcall( function()
            for v040, v041 in pairs( workspace.Debris:GetChildren()) do
                if v041.Name == "Bullet" then
                    v041:Destroy()
                end
            end
        end)
    end;
    if Toggles.Misc_RemoveBlood and Toggles.Misc_RemoveBlood.Value then
        pcall( function()
            for v040, v041 in pairs( workspace.Debris:GetChildren()) do
                if v041.Name == "SurfaceGui" then
                    v041:Destroy()
                end
            end
        end)
    end
end) v002:SetWatermarkVisibility( true) v002:SetChangelog( "• added welcome screen with changelog\n" .."• added unavailable toggle type\n"
.."• added player avatar + name in header\n" .."• instant defuse & plant anywhere improved\n" .."• added auto shoot with visibility checks\n"
.."• added peek assist release on shot\n" .."• full ui overhaul (new font, rounded corners, strokes)\n" .."• fixed notification animations\n"
.."• esp text matches menu style", "• migrated esp text from Drawing to TextLabel\n" .."• removed registry override on ToggleInner (color fix)\n"
.."• slider fill changed from pixel to scale-based\n" .."• added UIStroke to all esp labels for anti-aliasing")
local v073 = tick()
local v074 = 0;
local v075 = 0x422 - 0x3e6;
local v076 = game:GetService( 'RunService').RenderStepped:Connect( function()
    v074 = v074 + 1;
    if tick() - v073 >= 1 then
        v075 = v074;
        v073 = tick() v074 = 0
    end;
    local v077 = 0;
    pcall( function()
        v077 = math.floor( game:GetService( 'Stats').Network.ServerStatsItem[ 'Data Ping']:GetValue())
    end)
    if v077 == 0 then
        pcall( function()
            v077 = math.floor( LocalPlayer:GetNetworkPing() *( 0x6cd - 0x2e5))
        end)
    end;
    v002:SetWatermark(( 'get cracked by renzy. | %s fps | %s ms'):format( math.floor( v075), v077))
end) v002.KeybindFrame.Visible = true;
local v078 = { }
local v079 = game:GetService( "RunService").RenderStepped:Connect( function()
    if v002.Unloaded then
        return
    end;
    local v038 = game:GetService( "Players").LocalPlayer;
    local v080 = v038 and v038.Character;
    if not v080 then
        return
    end;
    local v081 = Toggles.Self_Chams and Toggles.Self_Chams.Value;
    if v081 then
        local v082 = Options.Self_ChamsColor.Value;
        local v083 = Options.Self_Material and Options.Self_Material.Value or "neon"
        local v084 = v083 == "forcefield" and Enum.Material.ForceField or v083 == "flat" and Enum.Material.SmoothPlastic or Enum.Material
        .Neon;
        for v040, v085 in pairs( v080:GetDescendants()) do
            if v085:IsA( "BasePart") and v085.Name ~= "HumanoidRootPart" then
                if not v078[ v085] then
                    v078[ v085] = {
                        Material = v085.Material,
                        Color = v085.Color,
                        Transparency = v085.Transparency
                    }
                end;
                pcall( function()
                    v085.Material = v084;
                    v085.Color = v082
                end)
            end
        end
    else
        for v085, v086 in pairs( v078) do
            pcall( function()
                if v085 and v085.Parent then
                    v085.Material = v086.Material;
                    v085.Color = v086.Color
                end
            end)
        end;
        v078 = { }
    end
end)
local v087 = nil;
local function v088( v089)
    local v090 = v089:FindFirstChild( "UpperTorso") or v089:FindFirstChild( "Torso")
    local v091 = v089:FindFirstChildOfClass( "Humanoid")
    if not v090 or not v091 then
        return
    end;
    local v092 = v091.RigType == Enum.HumanoidRigType.R15;
    local v093 = v092 and 0.5 or 0.5;
    local v094 = Instance.new( "Attachment") v094.Name = "AngelWingsAttachment" v094.Position = Vector3.new( 0, 0, v093) v094.Parent
    = v090;
    local v095 = Instance.new( "ParticleEmitter") v095.Name = "AngelWingsEmitter" v095.Texture = "rbxassetid://120599009244025" v095
    .Size = NumberSequence.new( {
        NumberSequenceKeypoint.new( 0, 6),
        NumberSequenceKeypoint.new( 1, 8)
    }) v095.LightEmission = 0.5;
    v095.Transparency = NumberSequence.new( {
        NumberSequenceKeypoint.new( 0, 0.1),
        NumberSequenceKeypoint.new( 1, 1)
    }) v095.ZOffset = 1;
    v095.Rate = 5;
    v095.Speed = NumberRange.new( 0) v095.LockedToPart = true;
    v095.Parent = v094;
    v087 = v094
end;
local function v096()
    if v087 then
        v087:Destroy() v087 = nil
    end
end;
local v038 = game:GetService( "Players").LocalPlayer;
Toggles.Self_AngelWings:OnChanged( function()
    if Toggles.Self_AngelWings.Value then
        if v038.Character then
            v088( v038.Character)
        end
    else
        v096()
    end
end) v038.CharacterAdded:Connect( function( v080)
    v096()
    if Toggles.Self_AngelWings and Toggles.Self_AngelWings.Value then
        task.spawn( function()
            task.wait( 1) v088( v080)
        end)
    end
end)
local v097 = game:GetService( "Players")
local LocalPlayer = v097.LocalPlayer;
local v098 = nil;
local v099 = nil;
local v100 = nil;
local v101 = false;
local function v102( v032)
    if not v032 or v032 == LocalPlayer then
        return false
    end;
    local v080 = v032.Character;
    if not v080 then
        return false
    end;
    local v103 = v080:FindFirstChild( "UpperTorso")
    if not v103 then
        return false
    end;
    local v104 = v032:FindFirstChild( "Status")
    local v105 = LocalPlayer:FindFirstChild( "Status")
    if v104 and v105 then
        local v106 = v104:FindFirstChild( "Team")
        local v107 = v105:FindFirstChild( "Team")
        local v108 = v104:FindFirstChild( "Alive")
        if not v106 or not v107 or not v108 then
            return false
        end;
        if v106.Value == "Spectator" then
            return false
        end;
        if not( Toggles.ESP_IgnoreTeam and not Toggles.ESP_IgnoreTeam.Value) then
            if v106.Value == v107.Value then
                return false
            end
        end;
        if not v108.Value then
            return false
        end;
        return true
    end;
    local v109 = v080:FindFirstChildOfClass( "Humanoid")
    if not v109 or v109.Health <= 0 then
        return false
    end;
    if not( Toggles.ESP_IgnoreTeam and not Toggles.ESP_IgnoreTeam.Value) then
        if v032.Team == LocalPlayer.Team then
            return false
        end
    end;
    return true
end;
local function v110( v023, v024)
    if Toggles.Exploit_Wallbang and Toggles.Exploit_Wallbang.Value then
        return true
    end;
    local v111 =( v024 - v023).Magnitude;
    local v112 =( v024 - v023).Unit;
    local v113 = v023;
    local v114 = 0;
    local v115 = 0;
    local v116 = {
        LocalPlayer.Character,
        workspace.CurrentCamera,
        workspace:FindFirstChild( "Debris")
    }
    for v040 = 1, 10 do
        local v117 = RaycastParams.new() v117.FilterType = Enum.RaycastFilterType.Blacklist;
        v117.FilterDescendantsInstances = v116;
        v117.IgnoreWater = true;
        local v118 = v111 -( v113 - v023).Magnitude;
        if v118 <= 0.1 then
            break
        end;
        local v119 = workspace:Raycast( v113, v112 * v118, v117)
        if not v119 then
            return true
        end;
        local v120 = v119.Instance;
        if not v120.CanCollide or v120.Transparency >= 1 then
            table.insert( v116, v120) continue
        end;
        if not( Toggles.Silent_AutoWall and Toggles.Silent_AutoWall.Value) then
            return false
        end;
        local v121 = v120.Name:lower():match( "nowallbang") or v120.Parent and v120.Parent.Name:lower():match( "nowallbang")
        if v121 then
            return false
        end;
        local v122 = v120.Material;
        local v123 = v122 == Enum.Material.Concrete or v122 == Enum.Material.Slate or v122 == Enum.Material.Granite or v122 == Enum.Material
        .Marble or v122 == Enum.Material.Brick or v122 == Enum.Material.Cobblestone or v122 == Enum.Material.Metal or v122 == Enum.Material
        .CorrodedMetal or v122 == Enum.Material.DiamondPlate or v122 == Enum.Material.Rock;
        v114 = v114 + 1;
        if v114 > 3 then
            return false
        end;
        local v124 = RaycastParams.new() v124.FilterType = Enum.RaycastFilterType.Whitelist;
        v124.FilterDescendantsInstances = {
            v120
        }
        local v125 = workspace:Raycast( v024, - v112 * v118, v124)
        local v126 = v125 and v125.Position or v024;
        local v127 =( v126 - v119.Position).Magnitude;
        if v123 and v127 > 1.2 then
            return false
        end;
        if v127 > 3.5 then
            return false
        end;
        v115 = v115 + v127;
        if v115 > 4.5 then
            return false
        end;
        v113 = v126 + v112 * 0.1;
        table.insert( v116, v120)
    end;
    return true
end;
local function v128()
    local v129 = workspace.CurrentCamera;
    if not v129 then
        return nil
    end;
    local v130 = Toggles.Silent_UseFOV and Toggles.Silent_UseFOV.Value;
    local v131 = v130 and( Options.Silent_FOV and Options.Silent_FOV.Value or 0x333 - 0x2cf) or math.huge;
    local v132 = Vector2.new( v129.ViewportSize.X / 2, v129.ViewportSize.Y / 2)
    local v133 = { }
    if Options.WC_Hitboxes then
        for v134, v135 in pairs( Options.WC_Hitboxes.Value) do
            if v135 then
                table.insert( v133, v134)
            end
        end
    end;
    if # v133 == 0 then
        table.insert( v133, "Head")
    end;
    local v136 = { }
    local v137 = Toggles.WC_PriorityBoneEnabled and Toggles.WC_PriorityBoneEnabled.Value;
    local v138 = { }
    if v137 and Options.WC_PriorityBone then
        for v134, v135 in pairs( Options.WC_PriorityBone.Value) do
            if v135 then
                table.insert( v138, v134) table.insert( v136, v134)
            end
        end
    end;
    for v040, v134 in ipairs( v133) do
        if not table.find( v136, v134) then
            table.insert( v136, v134)
        end
    end;
    local v139 = Toggles.WC_Multipoint and Toggles.WC_Multipoint.Value;
    local v140 =( Options.WC_MultipointScale and Options.WC_MultipointScale.Value or 0x3b4 - 0x378) /( 0xea - 0x86) * 0.5;
    local v141 = v131 + 1;
    local v142, v143, v144 = nil, nil, nil;
    for v040, v145 in pairs( v097:GetPlayers()) do
        if not v102( v145) then
            continue
        end;
        local v080 = v145.Character;
        if not v080 then
            continue
        end;
        for v040, v146 in ipairs( v136) do
            local v147 = v080:FindFirstChild( v146)
            if v147 and v147:IsA( "BasePart") then
                local v148 = v147.Position;
                local v149, v150 = v129:WorldToViewportPoint( v148)
                if v150 then
                    local v151 =( Vector2.new( v149.X, v149.Y) - v132).Magnitude;
                    if v151 <= v131 then
                        if v110( v129.CFrame.Position, v148) then
                            local v152 = v151;
                            if v137 and table.find( v138, v146) then
                                v152 = v152 -( 0x2923 - 0x213)
                            end;
                            if v152 < v141 then
                                v141 = v152;
                                v142 = v145;
                                v143 = v147;
                                v144 = v148
                            end
                        end
                    end
                end;
                if v139 then
                    local v153 = v147.Size * v140;
                    local v006 = v147.CFrame;
                    local v154 = { ( v006 * CFrame.new( 0, v153.Y, 0)).Position, ( v006 * CFrame.new( 0, - v153.Y, 0)).Position, ( v006 * CFrame.new( - v153.X, 0, 0)).Position, ( v006 * CFrame.new( v153.X, 0, 0)).Position, ( v006 * CFrame.new( 0, 0, - v153.Z)).Position, ( v006 * CFrame.new( 0, 0, v153.Z)).Position
                    }
                    for v040, v155 in ipairs( v154) do
                        local v156, v157 = v129:WorldToViewportPoint( v155)
                        if v157 then
                            local v010 =( Vector2.new( v156.X, v156.Y) - v132).Magnitude;
                            if v010 <= v131 then
                                if v110( v129.CFrame.Position, v155) then
                                    local v158 = v010 + 0x12e - 0x11f;
                                    if v137 and table.find( v138, v146) then
                                        v158 = v158 -( 0x2926 - 0x216)
                                    end;
                                    if v158 < v141 then
                                        v141 = v158;
                                        v142 = v145;
                                        v143 = v147;
                                        v144 = v155
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
    end;
    if v142 and v143 and v144 then
        return v142, v143, v144
    end;
    return nil
end;
local v159 = game:GetService( "Players").LocalPlayer:GetMouse()
local v160 = { }
local v161 = { }
for v162 = 1, 4 do
    local v163 = Drawing.new( "Line") v163.Thickness = 4;
    v163.Color = Color3.new( 0, 0, 0) v163.Visible = false;
    v161[ v162] = v163;
    local v164 = Drawing.new( "Line") v164.Thickness = 2;
    v164.Visible = false;
    v160[ v162] = v164
end;
local v165 = Drawing.new( "Text") v165.Size = 0x43 - 0x34;
v165.Font = 3;
v165.Center = true;
v165.Outline = true;
v165.Visible = false;
v165.Color = Color3.new( 1, 1, 1)
local v166 = Drawing.new( "Text") v166.Size = 0x311 - 0x301;
v166.Font = 3;
v166.Center = false;
v166.Outline = true;
v166.Visible = false;
local v167 = Drawing.new( "Text") v167.Size = 0x2ca - 0x2ba;
v167.Font = 3;
v167.Center = false;
v167.Outline = true;
v167.Visible = false;
local function v168( v169, v170, v171)
    return Color3.new( v169.R +( v170.R - v169.R) * v171, v169.G +( v170.G - v169.G) * v171, v169.B +( v170.B - v169.B) * v171)
end;
game:GetService( "RunService").RenderStepped:Connect( function()
    if v002.Unloaded then
        return
    end;
    v098, v099, v100 = v128()
    local v129 = workspace.CurrentCamera;
    local v132 = Vector2.new( v129.ViewportSize.X / 2, v129.ViewportSize.Y / 2)
    local v172 = Toggles.CH_Enabled and Toggles.CH_Enabled.Value;
    if v172 then
        local v169 = Options.CH_Color1.Value;
        local v170 = Options.CH_Color2.Value;
        local v173 = Options.CH_Color3.Value;
        local v174 = Options.CH_AnimSpeed and Options.CH_AnimSpeed.Value or 1;
        local v175 = tick() * v174;
        local v176 = v132;
        if Toggles.CH_OnTargets and Toggles.CH_OnTargets.Value then
            local v177 = nil;
            if Toggles.Vector_Enabled and Toggles.Vector_Enabled.Value and VectorAimbot_CurrentTarget and VectorAimbot_CurrentBone then
                local v178 = VectorAimbot_CurrentTarget.Character and VectorAimbot_CurrentTarget.Character:FindFirstChild( VectorAimbot_CurrentBone
                )
                if v178 then
                    local v155, v179 = v129:WorldToViewportPoint( v178.Position)
                    if v179 then
                        v177 = Vector2.new( v155.X, v155.Y)
                    end
                end
            elseif Toggles.Silent_Enabled and Toggles.Silent_Enabled.Value then
                local v180 = v099;
                if v180 then
                    local v155, v179 = v129:WorldToViewportPoint( v180.Position)
                    if v179 then
                        v177 = Vector2.new( v155.X, v155.Y)
                    end
                end
            end;
            if v177 then
                v176 = v177
            end
        end;
        local v181 = 6;
        local v182 = 0xd5 - 0xc7;
        local v183 = {
            Vector2.new( math.cos( v175 - math.pi / 2), math.sin( v175 - math.pi / 2)),
            Vector2.new( math.cos( v175), math.sin( v175)),
            Vector2.new( math.cos( v175 + math.pi / 2), math.sin( v175 + math.pi / 2)),
            Vector2.new( math.cos( v175 + math.pi), math.sin( v175 + math.pi))
        }
        local v184 = {
            v169,
            v168( v169, v170, 0.75),
            v170,
            v168( v170, v173, 0.75)
        }
        for v162 = 1, 4 do
            local v185 = v176 + v183[ v162] * v181;
            local v186 = v176 + v183[ v162] *( v181 + v182) v161[ v162].From = v185;
            v161[ v162].To = v186;
            v161[ v162].Visible = true;
            v160[ v162].From = v185;
            v160[ v162].To = v186;
            v160[ v162].Color = v184[ v162] v160[ v162].Visible = true
        end
    else
        for v162 = 1, 4 do
            v160[ v162].Visible = false;
            v161[ v162].Visible = false
        end
    end;
    if Toggles.Debug_RageBot and Toggles.Debug_RageBot.Value then
        local v187 = v172 and 0x3bf - 0x3a3 or 0x3a6 - 0x394;
        local v188 = Vector2.new( v132.X, v132.Y + v187)
        local v189 = ""
        if not( Toggles.Silent_Enabled and Toggles.Silent_Enabled.Value) then
            v189 = "[ragebot] disabled"
        elseif v098 and v099 then
            v189 = "[ragebot] locked on " ..v098.Name .." > " ..v099.Name
        else
            v189 = "[ragebot] waiting for target"
        end;
        v165.Color = Color3.new( 1, 1, 1) v165.Text = v189;
        v165.Position = v188;
        v165.Visible = true
    else
        v165.Visible = false
    end;
    if Toggles.Debug_ManualAA and Toggles.Debug_ManualAA.Value then
        local v190 = Options.Debug_ManualActiveColor and Options.Debug_ManualActiveColor.Value or Color3.fromRGB( 0xc3 - 0x19, 0, 0x3e8
        - 0x2e9)
        local v191 = Color3.fromRGB( 0x3d5 - 0x321, 0xe5 - 0x31, 0x475 - 0x3c1)
        local v192 = "none"
        local v193 = "none" pcall( function()
            if Options.AA_ManualLeftBind and Options.AA_ManualLeftBind.Value then
                local v041 = tostring( Options.AA_ManualLeftBind.Value)
                if v041 and v041 ~= "" and v041 ~= "Unknown" then
                    v192 = v041:lower()
                end
            end
        end) pcall( function()
            if Options.AA_ManualRightBind and Options.AA_ManualRightBind.Value then
                local v041 = tostring( Options.AA_ManualRightBind.Value)
                if v041 and v041 ~= "" and v041 ~= "Unknown" then
                    v193 = v041:lower()
                end
            end
        end)
        local v194 = Toggles.AA_ManualLeft and Toggles.AA_ManualLeft.Value;
        local v195 = Toggles.AA_ManualRight and Toggles.AA_ManualRight.Value;
        local v196 = v129.ViewportSize.Y / 2;
        v166.Text = "left [" ..v192 .."]" v166.Position = Vector2.new( 0x15e - 0x152, v196 -( 0x76 - 0x6a)) v166.Color = v194 and v190
        or v191;
        v166.Visible = true;
        v167.Text = "right [" ..v193 .."]" v167.Position = Vector2.new( 0x3f1 - 0x3e5, v196 + 6) v167.Color = v195 and v190 or v191;
        v167.Visible = true
    else
        v166.Visible = false;
        v167.Visible = false
    end
end) task.spawn( function()
    while task.wait( 1) do
        if v002.Unloaded then
            break
        end;
        pcall( function()
            local v197 = game:GetService( "CoreGui"):FindFirstChild( "LinoriaGui")
            if v197 then
                for v040, v198 in pairs( v197:GetDescendants()) do
                    if v198:IsA( "TextLabel") and v198.Text:match( "%[None%]") then
                        if v198.Parent and v198.Parent:IsA( "Frame") and v198.Parent.Name ~= v197.Name then
                            v198.Parent.Visible = false
                        else
                            v198.Visible = false
                        end
                    end
                end
            end
        end)
    end
end)
local v199 = { }
local v200 = { }
local v097 = game:GetService( "Players")
local v201 = game:GetService( "RunService")
local LocalPlayer = v097.LocalPlayer;
local v039 = game:GetService( "Workspace").CurrentCamera;
local v202 = v039;
local v203 = nil;
local v204 = nil;
local VectorAimbot_CurrentTarget = nil;
local v205;
v205 = hookmetamethod( game, "__index", function( self, v206)
    if not checkcaller() and self == LocalPlayer and( v206 == "Name" or v206 == "DisplayName") then
        if Toggles.Misc_NameProtectEnabled and Toggles.Misc_NameProtectEnabled.Value and Options.Misc_NameProtectName then
            local v207 = Options.Misc_NameProtectName.Value;
            if v207 and v207 ~= "" then
                return v207
            end
        end
    end;
    return v205( self, v206)
end) task.spawn( function()
    while task.wait( 0.5) do
        if v002.Unloaded then
            break
        end;
        if Toggles.Misc_NameProtectEnabled and Toggles.Misc_NameProtectEnabled.Value and Options.Misc_NameProtectName then
            local v207 = Options.Misc_NameProtectName.Value;
            if v207 == nil or v207 == "" then
                continue
            end;
            local v208 = LocalPlayer.Name;
            local v209 = LocalPlayer.DisplayName;
            local function v210( v211)
                return string.gsub( v211, "([%(%)%.%%%+%-%*%?%[%]%^%$])", "%%%1")
            end;
            local v212 = v210( v208)
            local v213 = v210( v209)
            local v214 = LocalPlayer:FindFirstChild( "PlayerGui")
            if v214 then
                for v040, v198 in ipairs( v214:GetDescendants()) do
                    if v198:IsA( "TextLabel") or v198:IsA( "TextButton") or v198:IsA( "TextBox") then
                        pcall( function()
                            local v215 = v198.Text;
                            if v215 and type( v215) == "string" then
                                if string.find( v215, v212) or string.find( v215, v213) then
                                    local v216 = string.gsub( v215, v212, v207) v216 = string.gsub( v216, v213, v207)
                                    if v216 and type( v216) == "string" then
                                        v198.Text = v216
                                    end
                                end
                            end
                        end)
                    end
                end
            end;
            for v040, v198 in ipairs( workspace:GetDescendants()) do
                if v198:IsA( "TextLabel") then
                    pcall( function()
                        local v215 = v198.Text;
                        if v215 and type( v215) == "string" then
                            if string.find( v215, v212) or string.find( v215, v213) then
                                local v216 = string.gsub( v215, v212, v207) v216 = string.gsub( v216, v213, v207)
                                if v216 and type( v216) == "string" then
                                    v198.Text = v216
                                end
                            end
                        end
                    end)
                end
            end
        end
    end
end)
local function v217( v145)
    if v199[ v145] then
        return
    end;
    local v218 = {
        boxOutline = Drawing.new( "Quad"),
        box = Drawing.new( "Quad"),
        healthBarOutline = Drawing.new( "Line"),
        healthBar = Drawing.new( "Line"),
        weaponText = Drawing.new( "Text"),
        nicknameText = Drawing.new( "Text"),
        distanceText = Drawing.new( "Text"),
        bones = { }
    }
    for v162 = 1, 0x348 - 0x33a do
        local v219 = Drawing.new( "Line") v219.Thickness = 1;
        v219.Transparency = 1;
        v218.bones[ v162] = v219
    end;
    v218.weaponText.Size = 0x242 - 0x235;
    v218.weaponText.Font = 0;
    v218.weaponText.Center = true;
    v218.weaponText.Outline = true;
    v218.weaponText.Transparency = 1;
    v218.nicknameText.Size = 0x37e - 0x371;
    v218.nicknameText.Font = 0;
    v218.nicknameText.Center = true;
    v218.nicknameText.Outline = true;
    v218.nicknameText.Transparency = 1;
    v218.distanceText.Size = 0x2a0 - 0x293;
    v218.distanceText.Font = 0;
    v218.distanceText.Center = true;
    v218.distanceText.Outline = true;
    v218.distanceText.Transparency = 1;
    v218.box.Thickness = 1;
    v218.box.Filled = false;
    v218.box.Transparency = 1;
    v218.boxOutline.Thickness = 2;
    v218.boxOutline.Filled = false;
    v218.boxOutline.Color = Color3.new( 0, 0, 0) v218.boxOutline.Transparency = 1;
    v218.healthBar.Thickness = 1.5;
    v218.healthBar.Transparency = 1;
    v218.healthBarOutline.Thickness = 3;
    v218.healthBarOutline.Color = Color3.new( 0, 0, 0) v218.healthBarOutline.Transparency = 1;
    v218.snapLine = Drawing.new( "Line") v218.snapLine.Thickness = 1;
    v218.snapLine.Transparency = 1;
    v218.chamsParts = { } v218.chamsGlowParts = { } v199[ v145] = v218
end;
local function v220( v145)
    if v199[ v145] then
        if v199[ v145].chamsParts then
            for v040, v221 in pairs( v199[ v145].chamsParts) do
                v221:Destroy()
            end;
            v199[ v145].chamsParts = nil
        end;
        if v199[ v145].chamsGlowParts then
            for v040, v221 in pairs( v199[ v145].chamsGlowParts) do
                v221:Destroy()
            end;
            v199[ v145].chamsGlowParts = nil
        end;
        for v040, v222 in pairs( v199[ v145]) do
            if type( v222) == "table" then
                for v040, v010 in pairs( v222) do
                    v010:Remove()
                end
            else
                v222:Remove()
            end
        end;
        v199[ v145] = nil
    end
end;
local function v223( v224)
    if v200[ v224] then
        return
    end;
    local v218 = {
        nameText = Drawing.new( "Text"),
        distanceText = Drawing.new( "Text"),
        ammoText = Drawing.new( "Text"),
        boxLines = { }
    }
    for v162 = 1, 0x19c - 0x190 do
        local v219 = Drawing.new( "Line") v219.Thickness = 1;
        v219.Transparency = 1;
        v218.boxLines[ v162] = v219
    end;
    v218.nameText.Size = 0x269 - 0x25c;
    v218.nameText.Font = 0;
    v218.nameText.Center = true;
    v218.nameText.Outline = true;
    v218.nameText.Transparency = 1;
    v218.distanceText.Size = 0x27d - 0x270;
    v218.distanceText.Font = 0;
    v218.distanceText.Center = true;
    v218.distanceText.Outline = true;
    v218.distanceText.Transparency = 1;
    v218.ammoText.Size = 0xbe - 0xb1;
    v218.ammoText.Font = 0;
    v218.ammoText.Center = true;
    v218.ammoText.Outline = true;
    v218.ammoText.Transparency = 1;
    v218.snapLine = Drawing.new( "Line") v218.snapLine.Thickness = 1;
    v218.snapLine.Transparency = 1;
    v200[ v224] = v218
end;
local function v225( v224)
    if v200[ v224] then
        for v040, v222 in pairs( v200[ v224]) do
            if type( v222) == "table" then
                for v040, v010 in pairs( v222) do
                    v010:Remove()
                end
            else
                v222:Remove()
            end
        end;
        v200[ v224] = nil
    end
end;
local function v226( v089)
    if not v089 then
        return nil
    end;
    local v103 = v089:FindFirstChild( "UpperTorso")
    if v103 and v103:IsA( "BasePart") then
        return v103.Position
    end;
    local v171 = v089:FindFirstChild( "Torso")
    if v171 and v171:IsA( "BasePart") then
        return v171.Position
    end;
    local v227 = v089:FindFirstChild( "HumanoidRootPart")
    if v227 and v227:IsA( "BasePart") then
        return v227.Position
    end;
    return nil
end;
local function v228()
    pcall( function()
        local v229 = { }
        for v224 in pairs( v200) do
            table.insert( v229, v224)
        end;
        for v040, v224 in ipairs( v229) do
            local v218 = v200[ v224]
            if not v218 then
                continue
            end;
            if not v224 or not v224.Parent then
                v225( v224) continue
            end;
            v218.snapLine.Visible = false;
            local v230 = false;
            local v231 = v224:IsA( "BasePart") and v224 or v224.PrimaryPart or v224:FindFirstChildWhichIsA( "BasePart")
            if v231 then
                local v155, v150 = v039:WorldToViewportPoint( v231.Position)
                if Toggles.WeaponESP_Snapline.Value then
                    local v232 = v226( LocalPlayer.Character)
                    if v232 then
                        local v038 = v039:WorldToViewportPoint( v232)
                        local v233 = v039:WorldToViewportPoint( v231.Position)
                        if v038.Z > 0 and v233.Z > 0 then
                            local v234 = Vector2.new( v038.X, v038.Y)
                            local v235 = Vector2.new( v233.X, v233.Y) v218.snapLine.Visible = true;
                            v218.snapLine.From = v234;
                            v218.snapLine.To = v235;
                            v218.snapLine.Color = Options.WeaponESP_SnaplineColor.Value
                        end
                    end
                end;
                if v150 then
                    v230 = true;
                    if Toggles.WeaponESP_Name.Value then
                        v218.nameText.Visible = true;
                        v218.nameText.Text = string.lower( v224.Name) v218.nameText.Color = Options.WeaponESP_NameColor.Value;
                        v218.nameText.Position = Vector2.new( v155.X, v155.Y -( 0x2c7 - 0x2b9))
                    else
                        v218.nameText.Visible = false
                    end;
                    if Toggles.WeaponESP_Distance.Value then
                        v218.distanceText.Visible = true;
                        local v151 = 0;
                        if LocalPlayer.Character and LocalPlayer.Character.PrimaryPart then
                            v151 = math.floor(( LocalPlayer.Character.PrimaryPart.Position - v231.Position).Magnitude)
                        end;
                        v218.distanceText.Text = string.format( "%d studs", v151) v218.distanceText.Color = Options.WeaponESP_DistanceColor.Value;
                        local v187 = v155.Y + 4;
                        v218.distanceText.Position = Vector2.new( v155.X, v187)
                    else
                        v218.distanceText.Visible = false
                    end;
                    if Toggles.WeaponESP_Ammo.Value then
                        v218.ammoText.Visible = true;
                        local v236 = v224:FindFirstChild( "Ammo")
                        local v237 = v224:FindFirstChild( "StoredAmmo")
                        local v238 = v236 and v236.Value or 0;
                        local v211 = v237 and v237.Value or 0;
                        v218.ammoText.Text = string.format( "%d / %d", v238, v211) v218.ammoText.Color = Options.WeaponESP_AmmoColor.Value;
                        local v239 = v155.Y + 4;
                        if Toggles.WeaponESP_Distance.Value then
                            v239 = v239 + 0x65 - 0x55
                        end;
                        v218.ammoText.Position = Vector2.new( v155.X, v239)
                    else
                        v218.ammoText.Visible = false
                    end;
                    if Toggles.WeaponESP_3DBox.Value then
                        local v007 = v224:IsA( "BasePart") and v224.Size or( v224:IsA( "Model") and v224:GetExtentsSize() or v231.Size)
                        local v006 = v224:IsA( "BasePart") and v224.CFrame or( v224:IsA( "Model") and v224:GetPivot() or v231.CFrame)
                        local v240 = v005( v006, v007)
                        local v241 = { }
                        local v242 = true;
                        for v162 = 1, 8 do
                            local v243, v157 = v039:WorldToViewportPoint( v240[ v162].Position) v241[ v162] = Vector2.new( v243.X, v243.Y)
                            if not v157 then
                                v242 = false
                            end
                        end;
                        if v242 then
                            local v244 = {
                                {
                                    1,
                                    2
                                },
                                {
                                    2,
                                    3
                                },
                                {
                                    3,
                                    4
                                },
                                {
                                    4,
                                    1
                                },
                                {
                                    5,
                                    6
                                },
                                {
                                    6,
                                    7
                                },
                                {
                                    7,
                                    8
                                },
                                {
                                    8,
                                    5
                                },
                                {
                                    1,
                                    5
                                },
                                {
                                    2,
                                    6
                                },
                                {
                                    3,
                                    7
                                },
                                {
                                    4,
                                    8
                                }
                            }
                            for v162, v245 in ipairs( v244) do
                                v218.boxLines[ v162].Visible = true;
                                v218.boxLines[ v162].From = v241[ v245[ 1]] v218.boxLines[ v162].To = v241[ v245[ 2]] v218.boxLines[ v162].Color = Options.WeaponESP_3DBoxColor
                                .Value
                            end
                        else
                            for v162 = 1, 0x162 - 0x156 do
                                v218.boxLines[ v162].Visible = false
                            end
                        end
                    else
                        for v162 = 1, 0x335 - 0x329 do
                            v218.boxLines[ v162].Visible = false
                        end
                    end
                end
            end;
            if not v230 then
                v218.nameText.Visible = false;
                v218.distanceText.Visible = false;
                v218.ammoText.Visible = false;
                for v162 = 1, 0x39b - 0x38f do
                    v218.boxLines[ v162].Visible = false
                end
            end
        end
    end)
end;
local function v246( v080)
    local v023 = v039.CFrame.Position;
    local v247 = v080.HumanoidRootPart.Position;
    local v112 = v247 - v023;
    local v248 = RaycastParams.new() v248.FilterType = Enum.RaycastFilterType.Blacklist;
    v248.FilterDescendantsInstances = {
        LocalPlayer.Character,
        v080
    }
    local v249 = workspace:Raycast( v023, v112, v248)
    return v249 == nil
end;
local function v250( v085, v080)
    local v023 = v039.CFrame.Position;
    local v247 = v085.Position;
    local v112 = v247 - v023;
    local v248 = RaycastParams.new() v248.FilterType = Enum.RaycastFilterType.Blacklist;
    v248.FilterDescendantsInstances = {
        LocalPlayer.Character,
        v080
    }
    local v249 = workspace:Raycast( v023, v112, v248)
    return v249 == nil
end;
local function v251( v252, v253, v254, v255, v256)
    if v256 == 'glow' then
        v256 = 'forcefield'
    end;
    if v256 ~= 'flat' and v256 ~= 'neon' and v256 ~= 'forcefield' then
        v256 = 'flat'
    end;
    if v256 == 'flat' then
        v252.Visible = true;
        v252.Color3 = v255;
        v253.CFrame = CFrame.new( 0, 0x18a0f - 0x370, 0)
    elseif v256 == 'neon' then
        v252.Visible = false;
        v253.CFrame = v254.CFrame;
        v253.Size = v254.Size + Vector3.new( 0.05, 0.05, 0.05) v253.Material = Enum.Material.Neon;
        v253.Color = v255;
        v253.Transparency = 0
    else
        v252.Visible = false;
        v253.CFrame = v254.CFrame;
        v253.Size = v254.Size + Vector3.new( 0.05, 0.05, 0.05) v253.Material = Enum.Material.ForceField;
        v253.Color = Color3.new( v255.R * 5, v255.G * 5, v255.B * 5) v253.Transparency = 0
    end
end;
local function v257()
    local v229 = { }
    for v145 in pairs( v199) do
        table.insert( v229, v145)
    end;
    for v040, v145 in ipairs( v229) do
        local v218 = v199[ v145]
        if not v218 or not v145.Parent then
            continue
        end;
        local v080 = v145.Character;
        local v230 = false;
        v218.snapLine.Visible = false;
        local v258 = false;
        if Toggles.ESP_IgnoreTeam.Value and v145.Team == LocalPlayer.Team then
            v258 = true
        end;
        if Toggles.ESP_IgnoreDead.Value and( not v080 or not v080:FindFirstChild( "Humanoid") or v080.Humanoid.Health <= 0) then
            v258 = true
        end;
        if not v258 and v080 and v080:FindFirstChild( "Humanoid") and v080:FindFirstChild( "HumanoidRootPart") and v080.Humanoid.Health
        > 0 and v080:FindFirstChild( "Head") then
            if Toggles.ESP_VisibleOnly.Value and not v246( v080) then
                v258 = true
            end
        end;
        if Toggles.ESP_Snapline.Value and not v258 and v080 and v080:FindFirstChild( "Humanoid") and v080:FindFirstChild( "HumanoidRootPart"
        ) and v080.Humanoid.Health > 0 and v080:FindFirstChild( "Head") then
            local v232 = v226( LocalPlayer.Character)
            local v259 = v226( v080)
            if v232 and v259 then
                local v038 = v039:WorldToViewportPoint( v232)
                local v260 = v039:WorldToViewportPoint( v259)
                if v038.Z > 0 and v260.Z > 0 then
                    local v234 = Vector2.new( v038.X, v038.Y)
                    local v235 = Vector2.new( v260.X, v260.Y) v218.snapLine.Visible = true;
                    v218.snapLine.From = v234;
                    v218.snapLine.To = v235;
                    v218.snapLine.Color = Options.ESP_SnaplineColor.Value
                end
            end
        end;
        if not v258 and v080 and v080:FindFirstChild( "Humanoid") and v080:FindFirstChild( "HumanoidRootPart") and v080.Humanoid.Health
        > 0 and v080:FindFirstChild( "Head") then
            local v261, v262 = v039:WorldToViewportPoint( v080.HumanoidRootPart.Position)
            if v262 then
                local v263 = v039:WorldToViewportPoint( v080.Head.Position)
                local v264 = math.clamp(( Vector2.new( v263.X, v263.Y) - Vector2.new( v261.X, v261.Y)).magnitude, 2, math.huge) v230 = true;
                if Toggles.ESP_Boxes.Value then
                    v218.box.Visible = true;
                    v218.boxOutline.Visible = true;
                    local v265 = Vector2.new( v261.X + v264, v261.Y - v264 * 2)
                    local v266 = Vector2.new( v261.X - v264, v261.Y - v264 * 2)
                    local v267 = Vector2.new( v261.X - v264, v261.Y + v264 * 2)
                    local v268 = Vector2.new( v261.X + v264, v261.Y + v264 * 2) v218.box.PointA = v265;
                    v218.box.PointB = v266;
                    v218.box.PointC = v267;
                    v218.box.PointD = v268;
                    v218.boxOutline.PointA = v265;
                    v218.boxOutline.PointB = v266;
                    v218.boxOutline.PointC = v267;
                    v218.boxOutline.PointD = v268;
                    v218.box.Color = Options.ESP_BoxesColor.Value
                else
                    v218.box.Visible = false;
                    v218.boxOutline.Visible = false
                end;
                if Toggles.ESP_HealthBar.Value then
                    v218.healthBar.Visible = true;
                    v218.healthBarOutline.Visible = true;
                    local v010 =( Vector2.new( v261.X - v264, v261.Y - v264 * 2) - Vector2.new( v261.X - v264, v261.Y + v264 * 2)).magnitude;
                    local v269 = v080.Humanoid.Health / v080.Humanoid.MaxHealth * v010;
                    v218.healthBarOutline.From = Vector2.new( v261.X - v264 - 4, v261.Y + v264 * 2) v218.healthBarOutline.To = Vector2.new( v261.X
                    - v264 - 4, v261.Y - v264 * 2) v218.healthBar.From = Vector2.new( v261.X - v264 - 4, v261.Y + v264 * 2) v218.healthBar.To = Vector2
                    .new( v261.X - v264 - 4, v261.Y + v264 * 2 - v269)
                    local v270 = v080.Humanoid.Health / v080.Humanoid.MaxHealth;
                    v218.healthBar.Color = Options.ESP_HealthGradientLow.Value:lerp( Options.ESP_HealthGradientHigh.Value, v270)
                else
                    v218.healthBar.Visible = false;
                    v218.healthBarOutline.Visible = false
                end;
                if Toggles.ESP_Nickname.Value then
                    v218.nicknameText.Visible = true;
                    v218.nicknameText.Text = string.lower( v145.Name) v218.nicknameText.Color = Options.ESP_NicknameColor.Value;
                    v218.nicknameText.Position = Vector2.new( v261.X, v261.Y - v264 * 2 -( 0x20e - 0x1fe))
                else
                    v218.nicknameText.Visible = false
                end;
                if Toggles.ESP_Weapon.Value then
                    v218.weaponText.Visible = true;
                    local v271 = "unknown"
                    local v272 = v080:FindFirstChild( "EquippedTool") or workspace:FindFirstChild( v145.Name) and workspace[ v145.Name]:FindFirstChild ( "EquippedTool")
                    if v272 then
                        if typeof( v272.Value) == "string" and # v272.Value > 0 then
                            v271 = string.lower( v272.Value)
                        elseif typeof( v272.Value) == "Instance" then
                            v271 = string.lower( v272.Value.Name)
                        elseif v272:IsA( "Tool") or v272:IsA( "Model") then
                            v271 = string.lower( v272.Name)
                        elseif v272.Value ~= nil then
                            v271 = string.lower( tostring( v272.Value))
                        end
                    else
                        local v273 = v080:FindFirstChildOfClass( "Tool")
                        if v273 then
                            v271 = string.lower( v273.Name)
                        end
                    end;
                    v218.weaponText.Text = v271;
                    v218.weaponText.Color = Options.ESP_WeaponColor.Value;
                    v218.weaponText.Position = Vector2.new( v261.X, v261.Y + v264 * 2 + 4)
                else
                    v218.weaponText.Visible = false
                end;
                if Toggles.ESP_Distance.Value then
                    v218.distanceText.Visible = true;
                    local v151 = 0;
                    if LocalPlayer.Character and LocalPlayer.Character:FindFirstChild( "HumanoidRootPart") then
                        v151 = math.floor(( LocalPlayer.Character.HumanoidRootPart.Position - v080.HumanoidRootPart.Position).Magnitude)
                    end;
                    v218.distanceText.Text = string.format( "%d studs", v151) v218.distanceText.Color = Options.ESP_DistanceColor.Value;
                    local v274 = v261.Y + v264 * 2 + 4;
                    if Toggles.ESP_Weapon.Value then
                        v274 = v274 + 0x33b - 0x32b
                    end;
                    v218.distanceText.Position = Vector2.new( v261.X, v274)
                else
                    v218.distanceText.Visible = false
                end;
                if Toggles.ESP_Skeleton.Value then
                    local v275 = v080.Humanoid.RigType == Enum.HumanoidRigType.R15;
                    local v276 = 0;
                    if v275 then
                        if v080:FindFirstChild( "UpperTorso") and v080:FindFirstChild( "LowerTorso") and v080:FindFirstChild( "LeftUpperArm") and v080
                        :FindFirstChild( "RightUpperArm") and v080:FindFirstChild( "LeftUpperLeg") and v080:FindFirstChild( "RightUpperLeg") then
                            v276 = 0x256 - 0x248;
                            local v277, v278 = v039:WorldToViewportPoint( v080.UpperTorso.Position), v039:WorldToViewportPoint( v080.LowerTorso.Position)
                            local v279, v280, v281 = v039:WorldToViewportPoint( v080.LeftUpperArm.Position), v039:WorldToViewportPoint( v080.LeftLowerArm.
                            Position), v039:WorldToViewportPoint( v080.LeftHand.Position)
                            local v282, v283, v284 = v039:WorldToViewportPoint( v080.RightUpperArm.Position), v039:WorldToViewportPoint( v080.RightLowerArm
                            .Position), v039:WorldToViewportPoint( v080.RightHand.Position)
                            local v285, v286, v287 = v039:WorldToViewportPoint( v080.LeftUpperLeg.Position), v039:WorldToViewportPoint( v080.LeftLowerLeg.
                            Position), v039:WorldToViewportPoint( v080.LeftFoot.Position)
                            local v288, v289, v290 = v039:WorldToViewportPoint( v080.RightUpperLeg.Position), v039:WorldToViewportPoint( v080.RightLowerLeg
                            .Position), v039:WorldToViewportPoint( v080.RightFoot.Position)
                            local function v291( v292, v293, v294)
                                v218.bones[ v292].From = Vector2.new( v293.X, v293.Y) v218.bones[ v292].To = Vector2.new( v294.X, v294.Y)
                            end;
                            v291( 1, v263, v277) v291( 2, v277, v278) v291( 3, v277, v279) v291( 4, v279, v280) v291( 5, v280, v281) v291( 6, v277, v282) v291 ( 7, v282, v283) v291( 8, v283, v284) v291( 9, v278, v285) v291( 10, v285, v286) v291( 0x1c7 - 0x1bc, v286, v287) v291( 0x125 -
                            0x119, v278, v288) v291( 0x2aa - 0x29d, v288, v289) v291( 0x3d - 0x2f, v289, v290)
                        end
                    else
                        if v080:FindFirstChild( "Torso") and v080:FindFirstChild( "Left Arm") and v080:FindFirstChild( "Right Arm") and v080:FindFirstChild ( "Left Leg") and v080:FindFirstChild( "Right Leg") then
                            v276 = 10;
                            local v295 = v080.Torso.Size.Y / 2;
                            local v277 = v039:WorldToViewportPoint(( v080.Torso.CFrame * CFrame.new( 0, v295, 0)).p)
                            local v296 = v039:WorldToViewportPoint(( v080.Torso.CFrame * CFrame.new( 0, - v295, 0)).p)
                            local v297 = v080[ "Left Arm"].Size.Y / 2;
                            local v279 = v039:WorldToViewportPoint(( v080[ "Left Arm"].CFrame * CFrame.new( 0, v297, 0)).p)
                            local v280 = v039:WorldToViewportPoint(( v080[ "Left Arm"].CFrame * CFrame.new( 0, - v297, 0)).p)
                            local v298 = v080[ "Right Arm"].Size.Y / 2;
                            local v282 = v039:WorldToViewportPoint(( v080[ "Right Arm"].CFrame * CFrame.new( 0, v298, 0)).p)
                            local v283 = v039:WorldToViewportPoint(( v080[ "Right Arm"].CFrame * CFrame.new( 0, - v298, 0)).p)
                            local v299 = v080[ "Left Leg"].Size.Y / 2;
                            local v285 = v039:WorldToViewportPoint(( v080[ "Left Leg"].CFrame * CFrame.new( 0, v299, 0)).p)
                            local v286 = v039:WorldToViewportPoint(( v080[ "Left Leg"].CFrame * CFrame.new( 0, - v299, 0)).p)
                            local v300 = v080[ "Right Leg"].Size.Y / 2;
                            local v288 = v039:WorldToViewportPoint(( v080[ "Right Leg"].CFrame * CFrame.new( 0, v300, 0)).p)
                            local v289 = v039:WorldToViewportPoint(( v080[ "Right Leg"].CFrame * CFrame.new( 0, - v300, 0)).p)
                            local function v291( v292, v293, v294)
                                v218.bones[ v292].From = Vector2.new( v293.X, v293.Y) v218.bones[ v292].To = Vector2.new( v294.X, v294.Y)
                            end;
                            v291( 1, v263, v277) v291( 2, v277, v296) v291( 3, v277, v279) v291( 4, v279, v280) v291( 5, v277, v282) v291( 6, v282, v283) v291 ( 7, v296, v285) v291( 8, v285, v286) v291( 9, v296, v288) v291( 10, v288, v289)
                        end
                    end;
                    for v162 = 1, 0x202 - 0x1f4 do
                        if v162 <= v276 then
                            v218.bones[ v162].Visible = true;
                            if isTarget and not Toggles.ESP_Boxes.Value then
                                v218.bones[ v162].Color = Options.ESP_TargetColor.Value
                            else
                                v218.bones[ v162].Color = Options.ESP_SkeletonColor.Value
                            end
                        else
                            v218.bones[ v162].Visible = false
                        end
                    end
                else
                    for v162 = 1, 0x3a0 - 0x392 do
                        v218.bones[ v162].Visible = false
                    end
                end;
                if Toggles.ESP_Chams.Value then
                    local v301 = Options.ESP_ChamsColor.Value;
                    for v040, v085 in pairs( v080:GetChildren()) do
                        if v085:IsA( "BasePart") and v085.Name ~= "HumanoidRootPart" then
                            local v302 = v250( v085, v080) and( Options.Chams_MaterialVisible and Options.Chams_MaterialVisible.Value or 'flat') or( Options
                            .Chams_MaterialInvisible and Options.Chams_MaterialInvisible.Value or 'neon')
                            if not v218.chamsParts[ v085] then
                                local v221 = Instance.new( "BoxHandleAdornment") v221.Size = v085.Size + Vector3.new( 0.01, 0.01, 0.01) v221.AlwaysOnTop = true
                                ;
                                v221.ZIndex = 5;
                                v221.Adornee = v085;
                                v221.Parent = v039;
                                v218.chamsParts[ v085] = v221
                            end;
                            v218.chamsParts[ v085].Size = v085.Size + Vector3.new( 0.01, 0.01, 0.01)
                            if not v218.chamsGlowParts[ v085] then
                                local v303 = Instance.new( "Part") v303.Name = "ChamsExtraPart" v303.CanCollide = false;
                                v303.Anchored = true;
                                v303.CastShadow = false;
                                v303.CanQuery = false;
                                v303.CanTouch = false;
                                v303.Material = Enum.Material.Neon;
                                v303.Size = v085.Size + Vector3.new( 0.05, 0.05, 0.05) v303.Parent = v039;
                                v218.chamsGlowParts[ v085] = v303
                            end;
                            v251( v218.chamsParts[ v085], v218.chamsGlowParts[ v085], v085, v301, v302)
                        end
                    end;
                    for v085, v221 in pairs( v218.chamsParts) do
                        if not v085 or not v085.Parent or v085.Parent ~= v080 then
                            v221:Destroy() v218.chamsParts[ v085] = nil
                        end
                    end;
                    for v085, v303 in pairs( v218.chamsGlowParts) do
                        if not v085 or not v085.Parent or v085.Parent ~= v080 then
                            v303:Destroy() v218.chamsGlowParts[ v085] = nil
                        end
                    end
                else
                    for v085, v304 in pairs( v218.chamsParts) do
                        v304.Visible = false
                    end;
                    for v085, v303 in pairs( v218.chamsGlowParts) do
                        v303.CFrame = CFrame.new( 0, 0x18743 - 0xa4, 0)
                    end
                end
            end
        end;
        if not v230 then
            v218.box.Visible = false;
            v218.boxOutline.Visible = false;
            v218.healthBar.Visible = false;
            v218.healthBarOutline.Visible = false;
            v218.weaponText.Visible = false;
            v218.nicknameText.Visible = false;
            v218.distanceText.Visible = false;
            for v162 = 1, 0x116 - 0x108 do
                v218.bones[ v162].Visible = false
            end;
            for v085, v304 in pairs( v218.chamsParts) do
                v304.Visible = false
            end;
            for v085, v303 in pairs( v218.chamsGlowParts) do
                v303.CFrame = CFrame.new( 0, 0x18723 - 0x84, 0)
            end
        end
    end
end;
local v305 = { }
local v306 = { }
local v307 = nil;
local function v308()
    return Toggles.Vis_Backtrack.Value
end;
local function v309()
    for v145, v310 in pairs( v306) do
        for v040, v311 in pairs( v310) do
            v311:Destroy()
        end;
        v306[ v145] = nil
    end
end;
local function v312()
    if not v308() then
        return
    end;
    local v313 = tick()
    local v314 = v313 - Options.Vis_BacktrackTime.Value /( 0x51c - 0x134)
    for v040, v145 in pairs( v097:GetPlayers()) do
        if v145 ~= LocalPlayer and v145.Character and v145.Character:FindFirstChild( "Humanoid") and v145.Character.Humanoid.Health > 0
        then
            local v315 = false;
            if Toggles.ESP_IgnoreTeam.Value and v145.Team == LocalPlayer.Team then
                v315 = true
            end;
            if not v315 then
                local v316 = v305[ v145] or { }
                local v317 = {
                    tick = v313,
                    parts = { }
                }
                for v040, v198 in pairs( v145.Character:GetChildren()) do
                    if v198:IsA( "BasePart") and v198.Name ~= "HumanoidRootPart" then
                        table.insert( v317.parts, {
                            size = v198.Size,
                            cframe = v198.CFrame,
                            name = v198.Name
                        })
                    end
                end;
                table.insert( v316, v317)
                while # v316 > 0 and v316[ 1].tick < v314 do
                    table.remove( v316, 1)
                end;
                v305[ v145] = v316;
                if Toggles.Vis_Backtrack.Value and # v316 > 0 then
                    local v318 = v316[ 1]
                    local v310 = v306[ v145] or { }
                    local v319 = { }
                    for v040, v320 in pairs( v318.parts) do
                        v319[ v320.name] = true;
                        local v321 = v310[ v320.name]
                        if not v321 then
                            v321 = Instance.new( "Part") v321.Anchored = true;
                            v321.CanCollide = false;
                            v321.CastShadow = false;
                            v321.CanQuery = false;
                            v321.CanTouch = false;
                            v321.Size = v320.size + Vector3.new( 0.01, 0.01, 0.01) v321.Parent = workspace.Terrain;
                            v310[ v320.name] = v321
                        end;
                        v321.CFrame = v320.cframe;
                        local v322 = Options.Vis_BacktrackMaterial.Value:lower()
                        if v322 == "neon" then
                            v321.Material = Enum.Material.Neon
                        elseif v322 == "forcefield" then
                            v321.Material = Enum.Material.ForceField
                        else
                            v321.Material = Enum.Material.SmoothPlastic
                        end;
                        v321.Color = Options.Vis_BacktrackColor.Value;
                        if v322 == "forcefield" then
                            v321.Transparency = 0
                        else
                            v321.Transparency = 0.5
                        end
                    end;
                    for v323, v324 in pairs( v310) do
                        if not v319[ v323] then
                            v324:Destroy() v310[ v323] = nil
                        end
                    end;
                    v306[ v145] = v310
                elseif not Toggles.Vis_Backtrack.Value and v306[ v145] then
                    for v040, v325 in pairs( v306[ v145]) do
                        v325:Destroy()
                    end;
                    v306[ v145] = nil
                end
            else
                if v306[ v145] then
                    for v040, v325 in pairs( v306[ v145]) do
                        v325:Destroy()
                    end;
                    v306[ v145] = nil
                end
            end
        else
            v305[ v145] = nil;
            if v306[ v145] then
                for v040, v325 in pairs( v306[ v145]) do
                    v325:Destroy()
                end;
                v306[ v145] = nil
            end
        end
    end;
    for v145, v310 in pairs( v306) do
        if not v097:FindFirstChild( v145.Name) then
            for v040, v311 in pairs( v310) do
                v311:Destroy()
            end;
            v306[ v145] = nil;
            v305[ v145] = nil
        end
    end
end;
local function v326()
    if v308() then
        if not v307 then
            v307 = v201.RenderStepped:Connect( v312)
        end
    else
        if v307 then
            v307:Disconnect() v307 = nil
        end;
        v309() v305 = { }
    end
end;
Toggles.Vis_Backtrack:OnChanged( v326) Toggles.ESP_Enabled:OnChanged( function()
    if Toggles.ESP_Enabled.Value then
        for v040, v145 in pairs( v097:GetPlayers()) do
            if v145 ~= LocalPlayer then
                v217( v145)
            end
        end;
        if not v203 then
            v203 = v201.RenderStepped:Connect( v257)
        end
    else
        local v229 = { }
        for v145 in pairs( v199) do
            table.insert( v229, v145)
        end;
        for v040, v145 in ipairs( v229) do
            v220( v145)
        end;
        if v203 then
            v203:Disconnect() v203 = nil
        end
    end
end) Toggles.WeaponESP_Enabled:OnChanged( function()
    if Toggles.WeaponESP_Enabled.Value then
        local v327 = game:GetService( "Workspace"):FindFirstChild( "Debris")
        if not v327 then
            return
        end;
        for v040, v224 in pairs( v327:GetChildren()) do
            if( v224:IsA( "Model") or v224:IsA( "BasePart")) and v224:FindFirstChild( "Ammo") then
                v223( v224)
            end
        end;
        if not v204 then
            v204 = v201.RenderStepped:Connect( v228)
        end
    else
        local v229 = { }
        for v224 in pairs( v200) do
            table.insert( v229, v224)
        end;
        for v040, v224 in ipairs( v229) do
            v225( v224)
        end;
        if v204 then
            v204:Disconnect() v204 = nil
        end
    end
end) v097.PlayerAdded:Connect( function( v145)
    if Toggles.ESP_Enabled.Value then
        v217( v145)
    end
end) v097.PlayerRemoving:Connect( function( v145)
    v220( v145)
end)
local v327 = game:GetService( "Workspace"):FindFirstChild( "Debris")
if v327 then
    v327.ChildAdded:Connect( function( v328)
        if Toggles.WeaponESP_Enabled.Value then
            task.delay( 0.1, function()
                if( v328:IsA( "Model") or v328:IsA( "BasePart")) and( v328:FindFirstChild( "Ammo") or v328:FindFirstChild( "StoredAmmo")) then
                    v223( v328)
                end
            end)
        end
    end) v327.ChildRemoved:Connect( function( v328)
        v225( v328)
    end)
end;
local v329 = {
    tracer = Drawing.new( "Line"),
    tracerOutline = Drawing.new( "Line"),
    nameText = Drawing.new( "Text")
} v329.tracer.Thickness = 1;
v329.tracer.Transparency = 1;
v329.tracerOutline.Thickness = 2;
v329.tracerOutline.Color = Color3.new( 0, 0, 0) v329.tracerOutline.Transparency = 1;
v329.nameText.Size = 0x1e0 - 0x1d3;
v329.nameText.Font = 2;
v329.nameText.Center = true;
v329.nameText.Outline = true;
v329.nameText.Transparency = 1;
local v330 = nil;
local function v331()
    local v332 = workspace:FindFirstChild( "C4")
    if not v332 or not Toggles.BombESP_Enabled.Value then
        v329.tracer.Visible = false;
        v329.tracerOutline.Visible = false;
        v329.nameText.Visible = false;
        return
    end;
    local v333 = v332:IsA( "BasePart") and v332 or v332:FindFirstChildWhichIsA( "BasePart")
    if not v333 then
        v329.tracer.Visible = false;
        v329.tracerOutline.Visible = false;
        v329.nameText.Visible = false;
        return
    end;
    local v155, v150 = v039:WorldToViewportPoint( v333.Position)
    if v150 then
        if Toggles.BombESP_Tracer.Value then
            v329.tracer.Visible = true;
            v329.tracerOutline.Visible = true;
            v329.tracer.From = Vector2.new( v039.ViewportSize.X * 0.5, v039.ViewportSize.Y) v329.tracer.To = Vector2.new( v155.X, v155.Y) v329
            .tracer.Color = Options.BombESP_TracerColor.Value;
            v329.tracerOutline.From = v329.tracer.From;
            v329.tracerOutline.To = v329.tracer.To
        else
            v329.tracer.Visible = false;
            v329.tracerOutline.Visible = false
        end;
        if Toggles.BombESP_Name.Value then
            v329.nameText.Visible = true;
            local v334 = "C4"
            local v335 = workspace:FindFirstChild( "Map")
            if v335 then
                local v336 = v335:FindFirstChild( "SpawnPoints")
                if v336 then
                    local v337 = v336:FindFirstChild( "C4Plant2")
                    local v338 = v336:FindFirstChild( "C4Plant")
                    if v337 and v337:FindFirstChild( "Planted") and v337.Planted.Value == true then
                        v334 = "C4 [a]"
                    elseif v338 and v338:FindFirstChild( "Planted") and v338.Planted.Value == true then
                        v334 = "C4 [b]"
                    end
                end
            end;
            v329.nameText.Text = v334;
            v329.nameText.Color = Options.BombESP_NameColor.Value;
            v329.nameText.Position = Vector2.new( v155.X, v155.Y -( 0x3b7 - 0x3a7))
        else
            v329.nameText.Visible = false
        end
    else
        v329.tracer.Visible = false;
        v329.tracerOutline.Visible = false;
        v329.nameText.Visible = false
    end
end;
Toggles.BombESP_Enabled:OnChanged( function()
    if Toggles.BombESP_Enabled.Value then
        if not v330 then
            v330 = v201.RenderStepped:Connect( v331)
        end
    else
        v329.tracer.Visible = false;
        v329.tracerOutline.Visible = false;
        v329.nameText.Visible = false;
        if v330 then
            v330:Disconnect() v330 = nil
        end
    end
end)
local function v339()
    local v335 = workspace:FindFirstChild( "Map")
    if not v335 then
        return
    end;
    local v336 = v335:FindFirstChild( "SpawnPoints")
    if not v336 then
        return
    end;
    local v337 = v336:FindFirstChild( "C4Plant2")
    local v338 = v336:FindFirstChild( "C4Plant")
    if v337 and v337:FindFirstChild( "Planted") then
        v337.Planted.Changed:Connect( function( v070)
            if v070 == true and Toggles.BombESP_Notification.Value then
                v002:NotifyMid( "bomb has been planted, plant: A", 5)
            end
        end)
    end;
    if v338 and v338:FindFirstChild( "Planted") then
        v338.Planted.Changed:Connect( function( v070)
            if v070 == true and Toggles.BombESP_Notification.Value then
                v002:NotifyMid( "bomb has been planted, plant: B", 5)
            end
        end)
    end
end;
v339()
local v159 = LocalPlayer:GetMouse()
local v340 = { }
local v341 = 0x80 - 0x40;
for v162 = 1, v341 do
    local v342 = Drawing.new( "Line") v342.Thickness = 1.5;
    v342.Visible = false;
    v340[ v162] = v342
end;
local v343 = Drawing.new( "Circle") v343.Thickness = 1;
v343.NumSides = 0xac - 0x6c;
v343.Filled = true;
v343.Transparency = 0.15;
v343.Visible = false;
local v344 = Drawing.new( "Circle") v344.Thickness = 3;
v344.NumSides = 0x26b - 0x22b;
v344.Filled = false;
v344.Color = Color3.new( 0, 0, 0) v344.Transparency = 0.5;
v344.Visible = false;
local function v345( v169, v170, v171)
    return Color3.new( v169.R +( v170.R - v169.R) * v171, v169.G +( v170.G - v169.G) * v171, v169.B +( v170.B - v169.B) * v171)
end;
local function v346( v171, v169, v170, v173)
    if v171 < 0.333 then
        return v345( v169, v170, v171 / 0.333)
    elseif v171 < 0.666 then
        return v345( v170, v173,( v171 - 0.333) / 0.333)
    else
        return v345( v173, v169,( v171 - 0.666) / 0.334)
    end
end;
game:GetService( "RunService").RenderStepped:Connect( function()
    if v002.Unloaded then
        return
    end;
    local v129 = workspace.CurrentCamera;
    local v347 = Toggles.Silent_ShowFOV and Toggles.Silent_ShowFOV.Value and Toggles.Silent_Enabled and Toggles.Silent_Enabled.Value
    ;
    if v347 then
        local v348 = Vector2.new( v129.ViewportSize.X / 2, v129.ViewportSize.Y / 2)
        local v349 = Options.Silent_FOV.Value;
        local v169 = Options.Silent_FOVColor1.Value;
        local v170 = Options.Silent_FOVColor2.Value;
        local v173 = Options.Silent_FOVColor3.Value;
        local v350 = tick() % 8 / 8;
        v344.Position = v348;
        v344.Radius = v349;
        v344.Visible = true;
        v343.Position = v348;
        v343.Radius = v349;
        v343.Color = v345( v345( v169, v170, 0.5), v173, 0.33) v343.Visible = true;
        for v162 = 1, v341 do
            local v351 = math.pi * 2 / v341 *( v162 - 1)
            local v352 = math.pi * 2 / v341 * v162;
            local v293 = v348 + Vector2.new( math.cos( v351) * v349, math.sin( v351) * v349)
            local v294 = v348 + Vector2.new( math.cos( v352) * v349, math.sin( v352) * v349)
            local v171 =(( v162 - 1) / v341 + v350) % 1;
            local v353;
            if v171 < 0.333 then
                v353 = v345( v169, v170, v171 / 0.333)
            elseif v171 < 0.666 then
                v353 = v345( v170, v173,( v171 - 0.333) / 0.333)
            else
                v353 = v345( v173, v169,( v171 - 0.666) / 0.334)
            end;
            v340[ v162].From = v293;
            v340[ v162].To = v294;
            v340[ v162].Color = v353;
            v340[ v162].Visible = true
        end
    else
        v344.Visible = false;
        v343.Visible = false;
        for v162 = 1, v341 do
            v340[ v162].Visible = false
        end
    end
end)
local v354 = Drawing.new( "Circle") v354.Thickness = 1;
v354.NumSides = 0x162 - 0x122;
v354.Filled = false;
v354.Transparency = 0.7;
v354.Visible = false;
local v355 = false;
local VectorAimbot_CurrentBone = nil;
local v356 = 0;
local v357 = 0;
local v358 = 0;
local function v359( v360)
    local v023 = v039.CFrame.Position;
    local v146 = VectorAimbot_CurrentBone or "Head"
    local v085 = v360:FindFirstChild( v146) or v360:FindFirstChild( "Head")
    if not v085 then
        return false
    end;
    local v247 = v085.Position;
    local v112 = v247 - v023;
    local v248 = RaycastParams.new() v248.FilterType = Enum.RaycastFilterType.Blacklist;
    v248.FilterDescendantsInstances = {
        LocalPlayer.Character,
        v360
    }
    local v249 = workspace:Raycast( v023, v112, v248)
    return v249 == nil
end;
local function v361()
    local v362 = { }
    local v135 = Options.Vector_Hitbox.Value;
    for v147, v363 in pairs( v135) do
        if v363 then
            table.insert( v362, v147)
        end
    end;
    if # v362 == 0 then
        table.insert( v362, "Head")
    end;
    return v362
end;
local function v364()
    local v365 = Options.Vector_FOV.Value;
    local v366 = nil;
    local v143 = nil;
    local v132 = Vector2.new( v039.ViewportSize.X / 2, v039.ViewportSize.Y / 2)
    local v367 = v361()
    local v368 = Options.Vector_TargetMethod.Value;
    for v040, v145 in pairs( v097:GetPlayers()) do
        if v102( v145) then
            if Toggles.Vector_Wallcheck.Value then
                if not v359( v145.Character) then
                    continue
                end
            end;
            local v369 = nil;
            local v370 = math.huge;
            if v368 == 'nearest to crosshair' then
                for v040, v371 in pairs( v367) do
                    local v372 = v145.Character:FindFirstChild( v371)
                    if not v372 then
                        continue
                    end;
                    local v155, v150 = v039:WorldToViewportPoint( v372.Position)
                    if v150 then
                        local v010 =( Vector2.new( v155.X, v155.Y) - v132).Magnitude;
                        if v010 < v370 then
                            v370 = v010;
                            v369 = v371
                        end
                    end
                end
            elseif v368 == 'random from hitboxes' then
                v369 = v367[ math.random( 1, # v367)]
                local v372 = v145.Character:FindFirstChild( v369)
                if v372 then
                    local v155, v150 = v039:WorldToViewportPoint( v372.Position)
                    if v150 then
                        v370 =( Vector2.new( v155.X, v155.Y) - v132).Magnitude
                    end
                end
            else
                v369 = v367[ 1] or "Head"
                local v372 = v145.Character:FindFirstChild( v369)
                if v372 then
                    local v155, v150 = v039:WorldToViewportPoint( v372.Position)
                    if v150 then
                        v370 =( Vector2.new( v155.X, v155.Y) - v132).Magnitude
                    end
                end
            end;
            if v369 and v370 < v365 then
                v365 = v370;
                v366 = v145;
                v143 = v369
            end
        end
    end;
    return v366, v143
end;
local v373 = game:GetService( "UserInputService")
local v374 = false;
v373.InputBegan:Connect( function( v375, v376)
    if v376 then
        return
    end;
    if v375.UserInputType == Enum.UserInputType.MouseButton1 then
        v374 = true
    end
end) v373.InputEnded:Connect( function( v375)
    if v375.UserInputType == Enum.UserInputType.MouseButton1 then
        v374 = false;
        v357 = 0;
        v358 = 0
    end
end)
local v377 = v201.RenderStepped:Connect( function( v378)
    if Toggles.Vector_ShowFOV.Value and Toggles.Vector_Enabled.Value then
        v354.Visible = true;
        v354.Radius = Options.Vector_FOV.Value;
        v354.Position = Vector2.new( v039.ViewportSize.X / 2, v039.ViewportSize.Y / 2) v354.Color = Options.Vector_FOVColor.Value
    else
        v354.Visible = false
    end;
    if not Toggles.Vector_Enabled.Value then
        return
    end;
    local v379 = not Toggles.Vector_UseBind.Value or v374;
    if not v379 then
        VectorAimbot_CurrentTarget = nil;
        VectorAimbot_CurrentBone = nil;
        return
    end;
    if not LocalPlayer.Character or not LocalPlayer.Character:FindFirstChild( "Head") then
        return
    end;
    if tick() - v356 < Options.Vector_KillDelay.Value /( 0x4a0 - 0xb8) then
        return
    end;
    if VectorAimbot_CurrentTarget and VectorAimbot_CurrentTarget.Character and VectorAimbot_CurrentTarget.Character:FindFirstChild ( "Humanoid") then
        if VectorAimbot_CurrentTarget.Character.Humanoid.Health <= 0 then
            v356 = tick() VectorAimbot_CurrentTarget = nil;
            VectorAimbot_CurrentBone = nil
        end
    end;
    if VectorAimbot_CurrentTarget and Toggles.Vector_Wallcheck.Value then
        if not v359( VectorAimbot_CurrentTarget.Character) then
            VectorAimbot_CurrentTarget = nil;
            VectorAimbot_CurrentBone = nil
        end
    end;
    if not VectorAimbot_CurrentTarget then
        VectorAimbot_CurrentTarget, VectorAimbot_CurrentBone = v364()
    end;
    if not VectorAimbot_CurrentTarget then
        return
    end;
    local v360 = VectorAimbot_CurrentTarget.Character;
    if not v360 then
        VectorAimbot_CurrentTarget = nil;
        return
    end;
    local v178 = v360:FindFirstChild( VectorAimbot_CurrentBone) or v360:FindFirstChild( "Head")
    if not v178 then
        VectorAimbot_CurrentTarget = nil;
        return
    end;
    local v380 = Options.Vector_Smoothness.Value;
    local v381 = math.clamp( 1 / v380, 0.01, 1)
    local v024 = v178.Position;
    if Toggles.Vector_CurveEnabled.Value then
        local v151 =( v039.CFrame.Position - v024).Magnitude;
        local v382 = Options.Vector_CurveIntensity.Value;
        local v383 = math.sin( tick() * v382) * v151 * 0.05;
        local v384 = math.cos( tick() * v382 * 0.7) * v151 * 0.05;
        v024 = v024 + v039.CFrame.RightVector * v383 + v039.CFrame.UpVector * v384
    end;
    local v385 = CFrame.new( v039.CFrame.Position, v024)
    if Toggles.Vector_RCSEnabled.Value and v374 then
        local v386 = Options.Vector_RCSY.Value /( 0xd3 - 0x6f) *( 0x3cf - 0x3a2) * v378;
        local v387 = Options.Vector_RCSX.Value /( 0xa3 - 0x3f) *( 0x401 - 0x3d4) * v378;
        local v388 = math.clamp( 1 / Options.Vector_RCSSmoothness.Value, 0.01, 1) v357 = v357 + v386;
        v358 = v358 + math.random( - 10, 10) /( 0x3cc - 0x368) * v387;
        v385 = v385 * CFrame.Angles( math.rad( - v357 * v388), math.rad( v358 * v388), 0)
    end;
    v039.CFrame = v039.CFrame:Lerp( v385, v381)
end)
local v389 = nil;
local v390 = { }
local v391 = false;
local function v392()
    v390 = { }
    local v335 = workspace:FindFirstChild( "Map")
    if not v335 then
        return
    end;
    for v040, v328 in pairs( v335:GetChildren()) do
        local v393 = v328.Name == "Geometry" and v328 or v328:FindFirstChild( "Geometry")
        if v393 then
            for v040, v085 in pairs( v393:GetDescendants()) do
                if v085:IsA( "BasePart") then
                    local v323 = v085.Name:lower()
                    local v394 = v085.Parent and v085.Parent.Name:lower() or ""
                    if not v323:match( "nowallbang") and not v394:match( "nowallbang") then
                        table.insert( v390, v085)
                    end
                end
            end
        end
    end;
    v391 = # v390 > 0
end;
local v373 = game:GetService( "UserInputService")
local v395 = nil;
local function v396()
    if v395 then
        return
    end;
    v395 = v201.Stepped:Connect( function()
        local v080 = LocalPlayer.Character;
        if not v080 then
            return
        end;
        for v040, v085 in pairs( v080:GetDescendants()) do
            if v085:IsA( "BasePart") then
                v085.CanCollide = false
            end
        end;
        local v227 = v080:FindFirstChild( "HumanoidRootPart")
        local v109 = v080:FindFirstChildOfClass( "Humanoid")
        if v227 then
            v227.Velocity = Vector3.new( 0, 0, 0)
        end;
        if v109 then
            v109:ChangeState( Enum.HumanoidStateType.Flying)
        end
    end)
end;
local function v397()
    if v395 then
        v395:Disconnect() v395 = nil
    end
end;
task.spawn( function()
    while task.wait( 1 /( 0x373 - 0x337)) do
        if v002.Unloaded then
            v397() break
        end;
        if not( Toggles.Misc_Noclip and Toggles.Misc_Noclip.Value) then
            v397() continue
        end;
        local v080 = LocalPlayer.Character;
        if not v080 then
            continue
        end;
        local v227 = v080:FindFirstChild( "HumanoidRootPart")
        local v109 = v080:FindFirstChildOfClass( "Humanoid")
        if not v227 then
            continue
        end;
        v396() v227.Velocity = Vector3.new( 0, 0, 0)
        if v109 then
            v109:ChangeState( Enum.HumanoidStateType.Flying)
        end;
        local v129 = workspace.CurrentCamera;
        local v398 = Options.Misc_NoclipSpeed.Value;
        local v399 = Vector3.new( 0, 0, 0)
        if v373:IsKeyDown( Enum.KeyCode.W) then
            v399 = v399 + v129.CFrame.LookVector
        end;
        if v373:IsKeyDown( Enum.KeyCode.S) then
            v399 = v399 - v129.CFrame.LookVector
        end;
        if v373:IsKeyDown( Enum.KeyCode.A) then
            v399 = v399 - v129.CFrame.RightVector
        end;
        if v373:IsKeyDown( Enum.KeyCode.D) then
            v399 = v399 + v129.CFrame.RightVector
        end;
        if v373:IsKeyDown( Enum.KeyCode.Space) then
            v399 = v399 + Vector3.new( 0, 1, 0)
        end;
        if v373:IsKeyDown( Enum.KeyCode.LeftControl) then
            v399 = v399 - Vector3.new( 0, 1, 0)
        end;
        if v399.Magnitude > 0 then
            v227.CFrame = v227.CFrame + v399.Unit * v398 /( 0x3db - 0x39f)
        end
    end
end) task.spawn( function()
    while task.wait( 1 /( 0x2b0 - 0x274)) do
        if v002.Unloaded then
            break
        end;
        local v080 = LocalPlayer.Character;
        if not v080 then
            continue
        end;
        local v227 = v080:FindFirstChild( "HumanoidRootPart")
        local v109 = v080:FindFirstChildOfClass( "Humanoid")
        if not v227 or not v109 then
            continue
        end;
        if Toggles.Misc_SpeedHack and Toggles.Misc_SpeedHack.Value and v109.MoveDirection.Magnitude > 0 then
            local v398 = Options.Misc_SpeedValue.Value;
            local v400 = Options.Misc_SpeedType.Value;
            if v400 == "velocity" then
                v227.Velocity = v109.MoveDirection * v398 + Vector3.new( 0, v227.Velocity.Y, 0)
            elseif v400 == "cframe" then
                v227.CFrame = v227.CFrame + v109.MoveDirection * v398 /( 0xff - 0xc3)
            end
        end
    end
end)
local v401 = nil;
pcall( function()
    for v040, v198 in pairs( game:GetService( "Players").LocalPlayer.PlayerScripts:GetDescendants()) do
        if v198:IsA( "LocalScript") then
            local v402 = getsenv( v198)
            if v402 and type( v402) == "table" then
                for v403, v041 in pairs( v402) do
                    if type( v041) == "table" and rawget( v041, "crouchcooldown") ~= nil then
                        v401 = v041;
                        break
                    end
                end
            end;
            if v401 then
                break
            end
        end
    end
end)
local v404;
v404 = LocalPlayer.CharacterAdded:Connect( function( v080)
    if v002.Unloaded then
        if v404 then
            v404:Disconnect()
        end;
        return
    end
end)
local function v405( v406)
    local v407 = v406 and v406:FindFirstChild( "Arms")
    if not v407 or not v407:IsA( "Model") then
        return { }, nil
    end;
    local v408 = { }
    local v409 = {
        [ "ECArms"] = true,
        [ "PTArms"] = true,
        [ "SPArms"] = true
    }
    for v040, v041 in pairs( v407:GetChildren()) do
        if v041:IsA( "BasePart") then
            table.insert( v408, v041)
        elseif not v409[ v041.Name] then
            for v040, v010 in pairs( v041:GetDescendants()) do
                if v010:IsA( "BasePart") then
                    table.insert( v408, v010)
                end
            end
        end
    end;
    return v408, v407
end;
local v410 = {
    'default',
    'forcefield',
    'neon',
    'glass',
    'plastic',
    'wood'
}
local function v411()
    local v041 = Options.Viewmodel_WeaponMaterial and Options.Viewmodel_WeaponMaterial.Value;
    if type( v041) == 'number' then
        return v410[ v041] or 'default'
    end;
    if type( v041) == 'string' then
        for v040, v412 in ipairs( v410) do
            if v412 == v041 then
                return v412
            end
        end;
        local v413 = string.lower( v041)
        for v040, v412 in ipairs( v410) do
            if string.lower( v412) == v413 then
                return v412
            end
        end
    end;
    return 'default'
end;
local v414 = v201.RenderStepped:Connect( function( v378)
    if not LocalPlayer.Character then
        return
    end;
    local v080 = LocalPlayer.Character;
    local v415 = v080:FindFirstChild( "HumanoidRootPart")
    local v109 = v080:FindFirstChild( "Humanoid")
    if not v415 or not v109 then
        return
    end;
    local v407 = workspace.CurrentCamera:FindFirstChild( "Arms")
    if v407 then
        local v416 = false;
        for v040, v085 in pairs( v407:GetDescendants()) do
            if v085:IsA( "BasePart") then
                v085.LocalTransparencyModifier = v416 and 1 or 0
            end
        end
    end;
    if Toggles.Misc_FOVChanger.Value then
        workspace.CurrentCamera.FieldOfView = Options.Misc_FOVValue.Value
    end;
    if Toggles.Misc_InfiniteCrouch.Value and v401 then
        pcall( function()
            v401.crouchcooldown = 0
        end)
    end
end)
local function v417()
    local v406 = workspace.CurrentCamera;
    if Toggles.Viewmodel_Enabled and Toggles.Viewmodel_Enabled.Value then
        if not v406 then
            return
        end;
        local v418, v407 = v405( v406)
        if not v407 then
            return
        end;
        if Toggles.Viewmodel_RemoveHands.Value then
            local v243 = v407:FindFirstChild( "PTArms")
            if v243 then
                for v040, v419 in ipairs( {
                    "Left Arm",
                    "Right Arm"
                }) do
                    local v420 = v243:FindFirstChild( v419)
                    if v420 then
                        for v040, v421 in ipairs( v420:GetDescendants()) do
                            if v421.Name == "Mesh" or v421:IsA( "SpecialMesh") or v421:IsA( "MeshPart") then
                                pcall( function()
                                    v421:Destroy()
                                end)
                            end
                        end
                    end
                end
            end
        end;
        local v422 = v411()
        local v423 = Options.Viewmodel_WeaponColor.Value or Color3.new( 1, 1, 1)
        for v040, v085 in ipairs( v418) do
            if not v085:GetAttribute( "OriginalMaterial") then
                v085:SetAttribute( "OriginalMaterial", v085.Material.Name)
            end;
            if v085:GetAttribute( "OrigR") == nil then
                local v291 = v085.Color;
                v085:SetAttribute( "OrigR", v291.R) v085:SetAttribute( "OrigG", v291.G) v085:SetAttribute( "OrigB", v291.B)
            end;
            if v422 ~= 'default' then
                pcall( function()
                    v085.Material = Enum.Material[ v422:sub( 1, 1):upper() ..v422:sub( 2)]
                    if v422 == 'forcefield' then
                        v085.Material = Enum.Material.ForceField
                    end
                end)
            end;
            v085.Color = v423
        end
    else
        if not v406 then
            return
        end;
        local v418 = v405( v406)
        for v040, v085 in ipairs( v418) do
            local v424 = v085:GetAttribute( "OriginalMaterial")
            if v424 then
                pcall( function()
                    v085.Material = Enum.Material[ v424]
                end)
            end;
            local v425 = v085:GetAttribute( "OrigR")
            if v425 ~= nil then
                pcall( function()
                    v085.Color = Color3.new( v425, v085:GetAttribute( "OrigG"), v085:GetAttribute( "OrigB"))
                end)
            end
        end
    end
end;
v201:BindToRenderStep( "SolanceViewmodel", Enum.RenderPriority.Last.Value, function()
    if v002.Unloaded then
        return
    end;
    if not LocalPlayer.Character then
        return
    end;
    local v080 = LocalPlayer.Character;
    if not v080:FindFirstChild( "HumanoidRootPart") or not v080:FindFirstChild( "Humanoid") then
        return
    end;
    pcall( v417)
end)
local v426 = { }
local v427 = nil;
local function v428( v085)
    if not v085:IsA( "BasePart") then
        return false
    end;
    local v323 = v085.Name:lower()
    local v394 = v085.Parent and v085.Parent.Name:lower() or ""
    if v323 == "killer" or v394 == "killers" or v323:match( "^kill") then
        return true
    end;
    for v040, v328 in pairs( v085:GetChildren()) do
        if v328:IsA( "Script") or v328:IsA( "LocalScript") then
            local v429 = v328.Name:lower()
            if v429:find( "kill") or v429:find( "damage") or v429:find( "hurt") then
                return true
            end
        end
    end;
    return false
end;
local function v430( v085)
    if v426[ v085] then
        return
    end;
    v426[ v085] = {
        CanCollide = v085.CanCollide,
        CanTouch = v085.CanTouch
    } v085.CanCollide = false;
    v085.CanTouch = false
end;
local function v431()
    for v085, v432 in pairs( v426) do
        if v085 and v085.Parent then
            pcall( function()
                v085.CanCollide = v432.CanCollide;
                v085.CanTouch = v432.CanTouch
            end)
        end
    end;
    v426 = { }
end;
Toggles.Misc_IgnoreKillers:OnChanged( function()
    if Toggles.Misc_IgnoreKillers.Value then
        local v335 = workspace:FindFirstChild( "Map")
        if v335 then
            for v040, v433 in pairs( v335:GetDescendants()) do
                if v428( v433) then
                    v430( v433)
                end
            end;
            v427 = v335.DescendantAdded:Connect( function( v433)
                task.wait()
                if Toggles.Misc_IgnoreKillers.Value and v428( v433) then
                    v430( v433)
                end
            end)
        end
    else
        if v427 then
            v427:Disconnect() v427 = nil
        end;
        v431()
    end
end) task.spawn( function()
    local v434 = false;
    local v435 = 0;
    local v436 = false;
    local v437 = 0;
    local function v438()
        if v434 then
            mouse1release() v434 = false
        end
    end;
    while task.wait() do
        if v002.Unloaded then
            v438() break
        end;
        local v439 = false;
        if LocalPlayer.Character and LocalPlayer.Character:FindFirstChild( "Humanoid") and LocalPlayer.Character.Humanoid.Health > 0 then
            v439 = true
        end;
        local v440 = v002.Toggled == true or false;
        if not v439 or v440 then
            v438() v436 = false;
            continue
        end;
        if Toggles.AutoShoot_Enabled and Toggles.AutoShoot_Enabled.Value then
            local v441 = false;
            local v247 = nil;
            if Toggles.Silent_Enabled and Toggles.Silent_Enabled.Value then
                if v098 and v100 then
                    v441 = true;
                    v247 = v098
                end
            else
                local v442, v443 = v364()
                if v442 and v442.Character then
                    local v178 = v442.Character:FindFirstChild( v443 or VectorAimbot_CurrentBone or "Head")
                    if v178 and v110( workspace.CurrentCamera.CFrame.Position, v178.Position) then
                        v441 = true;
                        v247 = v442
                    end
                end
            end;
            if v441 and not v436 then
                v435 = tick() v436 = true
            elseif not v441 and v436 then
                v436 = false;
                v438()
                if false then
                    Peek_AutoReturned = true;
                    Toggles.Peek_Enabled:SetValue( false)
                end
            end;
            if v441 then
                local v444 = tick() - v435 >= Options.AutoShoot_ShootDelay.Value /( 0x6d4 - 0x2ec)
                if v444 then
                    local v445 = false;
                    if Toggles.Exploit_FullAuto and Toggles.Exploit_FullAuto.Value then
                        v445 = true
                    else
                        local v446 = LocalPlayer.Character and LocalPlayer.Character:FindFirstChildOfClass( "Tool")
                        if v446 then
                            local v447 = v446:FindFirstChild( "Auto")
                            if v447 and v447:IsA( "BoolValue") then
                                v445 = v447.Value
                            end
                        end
                    end;
                    if v445 then
                        if not v434 then
                            mouse1press() v434 = true
                        end
                    else
                        v438()
                        if tick() - v437 >= Options.AutoShoot_SemiDelay.Value /( 0x40b - 0x23) then
                            mouse1press() task.wait( 0.01) mouse1release() v437 = tick()
                            if v247 and v247.Character and v247.Character:FindFirstChild( "Humanoid") then
                                if v247.Character.Humanoid.Health <= 0 then
                                    v436 = false
                                end
                            end
                        end
                    end
                end
            else
                v438()
            end
        else
            v438() v436 = false
        end
    end
end)
local v448 = { }
local v449 = false;
local function v450()
    if v449 then
        return
    end;
    v448.GlobalShadows = game.Lighting.GlobalShadows;
    v448.ClockTime = game.Lighting.ClockTime;
    v448.Brightness = game.Lighting.Brightness;
    v448.Ambient = game.Lighting.Ambient;
    v448.OutdoorAmbient = game.Lighting.OutdoorAmbient;
    v448.ColorShift_Top = game.Lighting.ColorShift_Top;
    v448.ColorShift_Bottom = game.Lighting.ColorShift_Bottom;
    v448.FogColor = game.Lighting.FogColor;
    v448.FogStart = game.Lighting.FogStart;
    v448.FogEnd = game.Lighting.FogEnd;
    v449 = true
end;
local v451 = v201.RenderStepped:Connect( function()
    if Toggles.Ambience_Enabled.Value then
        v450() game.Lighting.GlobalShadows = Toggles.Ambience_GlobalShadows.Value;
        game.Lighting.ClockTime = Options.Ambience_ClockTime.Value;
        game.Lighting.Brightness = Options.Ambience_Brightness.Value;
        game.Lighting.Ambient = Options.Ambience_AmbientColor.Value;
        game.Lighting.OutdoorAmbient = Options.Ambience_OutdoorAmbientColor.Value;
        game.Lighting.ColorShift_Top = Options.Ambience_ColorShift_Top.Value;
        game.Lighting.ColorShift_Bottom = Options.Ambience_ColorShift_Bottom.Value;
        game.Lighting.FogColor = Options.Ambience_FogColor.Value;
        game.Lighting.FogStart = Options.Ambience_FogStart.Value;
        game.Lighting.FogEnd = Options.Ambience_FogEnd.Value
    elseif v449 then
        game.Lighting.GlobalShadows = v448.GlobalShadows;
        game.Lighting.ClockTime = v448.ClockTime;
        game.Lighting.Brightness = v448.Brightness;
        game.Lighting.Ambient = v448.Ambient;
        game.Lighting.OutdoorAmbient = v448.OutdoorAmbient;
        game.Lighting.ColorShift_Top = v448.ColorShift_Top;
        game.Lighting.ColorShift_Bottom = v448.ColorShift_Bottom;
        game.Lighting.FogColor = v448.FogColor;
        game.Lighting.FogStart = v448.FogStart;
        game.Lighting.FogEnd = v448.FogEnd;
        v449 = false
    end
end) v002:OnUnload( function()
    v076:Disconnect()
    if v203 then
        v203:Disconnect()
    end;
    if v204 then
        v204:Disconnect()
    end;
    if v330 then
        v330:Disconnect()
    end;
    if SilentAimbot_RenderConnection then
        SilentAimbot_RenderConnection:Disconnect()
    end;
    if v377 then
        v377:Disconnect()
    end;
    if v389 then
        v389:Disconnect()
    end;
    if AntiAim_Connection then
        AntiAim_Connection:Disconnect()
    end;
    if v414 then
        v414:Disconnect()
    end;
    pcall( function()
        v201:UnbindFromRenderStep( "SolanceViewmodel")
    end)
    if v451 then
        v451:Disconnect()
    end;
    if Hitsound_Connection then
        Hitsound_Connection:Disconnect()
    end;
    if Particle_RenderConnection then
        Particle_RenderConnection:Disconnect()
    end;
    if v071 then
        v071:Disconnect()
    end;
    if v017 then
        v017:Disconnect()
    end;
    if v449 then
        game.Lighting.GlobalShadows = v448.GlobalShadows;
        game.Lighting.ClockTime = v448.ClockTime;
        game.Lighting.Brightness = v448.Brightness;
        game.Lighting.Ambient = v448.Ambient;
        game.Lighting.OutdoorAmbient = v448.OutdoorAmbient;
        game.Lighting.ColorShift_Top = v448.ColorShift_Top;
        game.Lighting.ColorShift_Bottom = v448.ColorShift_Bottom;
        game.Lighting.FogColor = v448.FogColor;
        game.Lighting.FogStart = v448.FogStart;
        game.Lighting.FogEnd = v448.FogEnd
    end;
    local v452 = { }
    for v145 in pairs( v199) do
        table.insert( v452, v145)
    end;
    for v040, v145 in ipairs( v452) do
        v220( v145)
    end;
    local v453 = { }
    for v224 in pairs( v200) do
        table.insert( v453, v224)
    end;
    for v040, v224 in ipairs( v453) do
        v225( v224)
    end;
    if v307 then
        v307:Disconnect()
    end;
    for v040, v310 in pairs( v306) do
        for v040, v311 in pairs( v310) do
            v311:Destroy()
        end
    end;
    v306 = { } v329.tracer:Remove() v329.tracerOutline:Remove() v329.nameText:Remove() v354:Remove()
    for v454, v040 in pairs( {
        Exploit_Shotgun = true,
        Exploit_RapidFire = true,
        Exploit_FullAuto = true,
        Exploit_InstaEquip = true,
        Exploit_InstaReload = true,
        Exploit_NoSpread = true,
        Exploit_Wallbang = true
    }) do
        if Toggles[ v454] then
            Toggles[ v454]:SetValue( false)
        end
    end;
    if v205 then
        hookmetamethod( game, "__index", v205)
    end;
    if oldNamecall then
        hookmetamethod( game, "__namecall", oldNamecall)
    end;
    getgenv().Solance_CounterBlox_Loaded = nil;
    v002.Unloaded = true
end)
local v455 = v012.skins:AddLeftGroupbox( 'inventory changer')
local v456 = nil;
local v457 = nil;
task.spawn( function()
    pcall( function()
        local v458 = game:GetService( "Players").LocalPlayer.PlayerGui:WaitForChild( "Client", 5)
        if v458 and getsenv then
            v456 = AntiReverse.AllowCall( function()
                return getsenv( v458)
            end)
            if v456 then
                v457 = v456.CurrentInventory
            end
        end
    end)
end) v455:AddButton( 'Default', function()
    if not v456 then
        return v002:NotifyMid( "Executor does not support getsenv!", 3)
    end;
    if v457 then
        v456.CurrentInventory = v457;
        local v459 = game:GetService( "Players").LocalPlayer.PlayerGui.GUI:FindFirstChild( "Inventory&Loadout")
        if v459 and v459.Visible then
            v459.Visible = false;
            v459.Visible = true
        end;
        v002:NotifyMid( "Restored default inventory.", 2)
    end
end) v455:AddButton( 'Unlock All', function()
    if not v456 then
        return v002:NotifyMid( "Executor does not support getsenv!", 3)
    end;
    local v043 = game:GetService( "ReplicatedStorage"):FindFirstChild( "Weapons")
    local v460 = { } pcall( function()
        if game:GetService( "ReplicatedStorage"):FindFirstChild( "Skins") and v043 then
            for v162, v041 in pairs( game:GetService( "ReplicatedStorage").Skins:GetChildren()) do
                if v041:IsA( "Folder") and v043:FindFirstChild( v041.Name) then
                    table.insert( v460, {
                        v041.Name .."_Stock"
                    })
                    for v461, v462 in pairs( v041:GetChildren()) do
                        if v462.Name ~= "Stock" then
                            table.insert( v460, {
                                v041.Name .."_" ..v462.Name
                            })
                        end
                    end
                end
            end
        end;
        if game:GetService( "ReplicatedStorage"):FindFirstChild( "Gloves") then
            for v162, v041 in pairs( game:GetService( "ReplicatedStorage").Gloves:GetChildren()) do
                if v041:IsA( "Folder") and v041.Name ~= "Models" then
                    for v461, v462 in pairs( v041:GetChildren()) do
                        table.insert( v460, {
                            v041.Name .."_" ..v462.Name
                        })
                    end
                end
            end
        end;
        v456.CurrentInventory = v460;
        local v459 = game:GetService( "Players").LocalPlayer.PlayerGui.GUI:FindFirstChild( "Inventory&Loadout")
        if v459 then
            local v463 = v459.Visible;
            v459.Visible = false;
            task.wait() v459.Visible = true;
            task.wait()
            if not v463 then
                v459.Visible = false
            end
        end;
        pcall( function()
            if v456.LoadInventory then
                v456.LoadInventory()
            end;
            if v456.RefreshInventory then
                v456.RefreshInventory()
            end;
            if v456.UpdateInventory then
                v456.UpdateInventory()
            end
        end) v002:NotifyMid( "Unlocked all skins! Open inventory to apply.", 3)
    end)
end)
local v464 = v012[ 'ui settings']:AddLeftGroupbox( 'menu') v464:AddButton( 'unload', function()
    v002:Unload()
end) v464:AddLabel( 'menu bind'):AddKeyPicker( 'MenuKeybind', {
    Default = 'End',
    NoUI = true,
    Text = 'menu keybind'
}) v464:AddToggle( 'UI_Watermark', {
    Text = 'watermark',
    Default = true
}):OnChanged( function()
    v002:SetWatermarkVisibility( Toggles.UI_Watermark.Value)
end) v464:AddToggle( 'UI_Keybinds', {
    Text = 'keybinds',
    Default = false
}):OnChanged( function()
    v002.KeybindFrame.Visible = Toggles.UI_Keybinds.Value
end) v464:AddToggle( 'UI_ProtectNameInUI', {
    Text = 'protect name in ui',
    Default = true
}):OnChanged( function()
    v002:UpdateWelcomeName()
end)
if Toggles.Misc_NameProtectEnabled then
    Toggles.Misc_NameProtectEnabled:OnChanged( function()
        v002:UpdateWelcomeName()
    end)
end;
v002.ToggleKeybind = Options.MenuKeybind;
v003:SetLibrary( v002) v004:SetLibrary( v002) v004:IgnoreThemeSettings() v004:SetIgnoreIndexes( {
    'MenuKeybind'
}) v003:SetFolder( 'solance') v004:SetFolder( 'solance/counterblox') v004:BuildConfigSection( v012[ 'ui settings']) v003:ApplyToTab ( v012[ 'ui settings'])
local v465 = v012.misc:AddRightGroupbox( 'aspect ratio') v465:AddToggle( 'Screen_AspectRatio', {
    Text = 'enabled',
    Default = false,
    Tooltip = 'stretch screen resolution locally'
}) v465:AddSlider( 'Screen_AspectRatioValue', {
    Text = 'ratio value',
    Default = 0.6,
    Min = 0.1,
    Max = 2.0,
    Rounding = 2,
    Compact = true
})
local v466;
v466 = hookmetamethod( game, "__newindex", function( v467, v468, v469)
    if v467 == workspace.CurrentCamera and v468 == "CFrame" and typeof( v469) == "CFrame" then
        if Toggles.Screen_AspectRatio and Toggles.Screen_AspectRatio.Value then
            local v470 = Options.Screen_AspectRatioValue and Options.Screen_AspectRatioValue.Value or 0.6;
            v469 = v469 * CFrame.new( 0, 0, 0, 1, 0, 0, 0, v470, 0, 0, 0, 1)
        end;
        if false then
            local v080 = game:GetService( "Players").LocalPlayer.Character;
            local v109 = v080 and v080:FindFirstChildOfClass( "Humanoid")
            if v109 and v109.Health > 0 then
                local v029 = Options.Exploit_ThirdPersonDistance and Options.Exploit_ThirdPersonDistance.Value or 10;
                v469 = v469 * CFrame.new( 0, 0, v029)
            end
        end
    end;
    return v466( v467, v468, v469)
end)

end
local renzyOk,renzyResult=xpcall(function()
    return runRecovered(table.unpack(renzyArguments,1,renzyArguments.n))
end,function(message)
    if debug and type(debug.traceback)=="function"then return debug.traceback(tostring(message),2)end
    return tostring(message)
end)
local renzyRemaining=0.85-(os.clock()-renzyStarted)
if renzyOk and renzyRemaining>0 then task.wait(renzyRemaining)end
closeRenzyLoader()
if not renzyOk then
    getgenv().Solance_CounterBlox_Loaded=nil
    error(renzyResult,0)
end
return renzyResult
