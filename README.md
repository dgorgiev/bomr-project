# bomr-project

## Task assignment

| Task | Description | Assignee |
| --- | --- | --- |
| Motion control | Wheel odometry, actuator control, motion estimation | Mamoun |
| Vision | Mapping, target and obstacle detection, and robot tracking,  | Emma, David |
| Pose estimation | Sensor fusion and state estimation using filtering techniques | Mamoun |
| Navigation | Path planning, local obstacle avoidance, and global route execution | Viktor |

## Interaction map

```mermaid
%%{init: { 'flowchart': { 'curve': 'basis' } } }%%
flowchart LR
    V["Vision"]
    N["Navigation"]
    P["Pose estimation"]
    M["Motion control"]

    V -- "map, target" --> N
    V -- "robot position" --> P
    N -- "path" --> M
    P -- "robot pose" --> N
    M -- "odometry" --> P
    P -- "pose" --> M

    linkStyle default stroke:#3b3b3b,stroke-width:1.5px
```


