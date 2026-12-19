# A05 tuning

The tuning task drives the passive A-string tuner and evaluates the expert from the shaft encoder and swept pick geometry.

```mermaid
flowchart LR
    Robot[Two arms] --> Pick[Mounted blade]
    Robot --> Clutch[Clutch and brake] --> Shaft[Worm shaft]
    Shaft -->|Every physics step| Clutch
    Shaft --> Pitch[Nominal pitch]
    Pick -->|Control interval| Crossing[Soundhole crossing]
    Pitch --> Crossing --> Expert[Pluck and turn expert]
    Expert --> Robot
    Crossing --> Score[Released pitch, travel and framing]
    Pitch --> Score
```

The modeled soprano has four posts and one installed A string. The motion controller uses the existing nominal tension law for feedback and scoring. A crossing identifies a stroke for the expert. Its tolerance cannot establish blade compression, contact work or radiated pressure. The task records no fixed-energy pluck.

The string drive samples the mounted blade and shaft after each scene update. It projects the blade into a right-handed frame at the material node of the tapered A string, with the first axis running from nut to saddle. The measured tension change per radian and the speaking length compliance determine the effective take-up relative to the settled shaft. The shaft is a prescribed boundary. The robot receives no reaction from the string solver.
