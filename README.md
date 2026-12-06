# bomr-project

Our Thymio uses an overhead camera and its onboard sensors to navigate a printed arena, avoid obstacles, and reach a goal.

## Contributions

| Assignee | Task | SCIPER |
| --- | --- | --- |
| Mamoun | Motion control and filtering | 376698 |
| Emma | Mapping and obstacle detection | 362698 |
| David | Robot tracking and integration  | 362628 |
| Viktor | Local and global navigation | 380517 |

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

## Demo

[![Video 1 — Thymio navigating around an obstacle](./assets/recording-1-x2.webp)](./assets/recording-1-x2.webp)

[Open Video 1](./assets/recording-1-x2.webp)
