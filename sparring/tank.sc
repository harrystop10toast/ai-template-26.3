// Programmed sparring partner for Carpet's fake player: shields, hits back, eats when hurt.
// Copy into <world>/scripts/, then in game:  /tank spawn   /tank remove
// The kit comes from arsenal_play.py:  --opponent Tank --setup

__config() -> {
    'scope' -> 'global',
    'stay_loaded' -> true,
    'commands' -> {'spawn' -> 'spawn_tank', 'remove' -> 'remove_tank'}
};

global_last_swing = 0;
global_eating = 0;
global_tick = 0;
global_guard = false;
global_armed = true;
global_wanted = false;
global_gone = 0;

spawn_tank() -> (
    global_wanted = true;
    owner = filter(player('all'), _~'name' != 'Tank'):0;
    v = pos(owner);
    run(str('player Tank spawn at %.1f %.1f %.1f', v:0 + 4, v:1, v:2));
    // the console's spawn takes the world's game mode, which may be creative
    schedule(5, _() -> run('gamemode survival Tank'))
);
remove_tank() -> (global_wanted = false; run('player Tank kill'));

// stops everything (the shield comes down with it)
drop() -> (run('player Tank stop'); global_guard = false);
// started only once: repeating the command would lower the shield each tick
guard() -> if(!global_guard, run('player Tank use continuous'); global_guard = true);

__on_tick() -> (
    global_tick += 1;
    tank = player('Tank');
    if(!tank,
        // back again three seconds after dying
        global_guard = false;
        global_eating = 0;
        global_gone = global_gone + 1;
        if(global_wanted && global_gone >= 60, global_gone = 0; spawn_tank());
        return()
    );
    global_gone = 0;
    foes = filter(player('all'), _ != tank && _~'gamemode' == 'survival');
    if(!foes, return());
    foe = foes:0;
    d = pos(foe) - pos(tank);
    flat = sqrt(d:0 * d:0 + d:2 * d:2);
    modify(tank, 'yaw', atan2(-d:0, d:2));
    modify(tank, 'pitch', -atan2(d:1, flat));
    health = tank~'health';

    // eat a golden apple when there is room to
    if(global_eating == 0 && health < 12 && (flat > 6 || health < 6), global_eating = 34);
    if(global_eating > 0,
        if(global_eating == 34, drop(); run('player Tank hotbar 8'); run('player Tank use continuous'); global_armed = true);
        global_eating = global_eating - 1;
        if(global_eating == 0, drop());
        run('player Tank move backward');
        return()
    );

    diving = d:1 > 1;
    // 14 ticks behind the shield (hotbar 9), then 20 with the sword out to strike
    if(global_tick % 34 >= 14 && flat < 5 && !diving,
        if(!global_armed, drop(); run('player Tank hotbar 2'); global_armed = true; global_last_swing = global_tick);
        if(global_tick - global_last_swing >= 13 && flat < 3,
            run('player Tank attack once'); global_last_swing = global_tick)
    ,
        if(global_armed, run('player Tank hotbar 9'); global_armed = false);
        guard()
    );
    run(if(flat > 2.6, 'player Tank move forward', 'player Tank move'))
);
