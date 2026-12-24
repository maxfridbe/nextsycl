# Prompting MOSS-SoundEffect v2.0 (sound effects)

One text makes a sound: a **description** (`instructions`) of what you want to hear. No lyrics, no voices, no recording.

## The description
Say what makes the sound, where it is, and how it moves - one or two plain sentences, English or Chinese. The model was
trained on captions of natural environments, city scenes, animals and creatures, human actions (footsteps, typing, doors,
cooking) and short musical or percussive clips.

- `A dog barking loudly in a park.`
- `Heavy rain on a tin roof, distant thunder rolling.`
- `The crisp, rhythmic click-clack of fast typing on a mechanical keyboard.`
- `A single leather boot steps firmly onto a damp stone floor.`
- `A busy city street: car horns, a passing bus, footsteps on wet pavement.`

Speech and full songs are not what it is for (use a speech or music model). The engine appends `duration: X.Xs` to your
description, as the model saw it in training; leave that to it (option `duration-suffix: 0` turns it off).

## Length, steps and guidance
- `seconds`: 0.1 to 30, to a tenth of a second (default 10). The model always shapes a 30-second latent and keeps the length
  asked, so a short clip costs nearly as much as a long one.
- `steps` (default 100) and `cfg` (guidance, default 4) are the model's recommended settings. Fewer steps are faster and
  coarser; cfg 1 turns guidance off (half the work, usually blander sound).
- `seed`: the same seed and settings give the same sound.

## Options
- `negative`: a negative prompt for the guidance (default: empty, as the model's pipeline), e.g. `speech, music`.
- `shift`: the flow schedule's shift (default 5).
- `decode-margin`: latent frames decoded past the end (default 16); `full` decodes the whole 30 s as the reference does
  (slower, the same sound).
