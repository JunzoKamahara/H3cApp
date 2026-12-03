# Writing a prompt for the H3 video model

The H3 video model was trained on prompts in one fixed format. This page describes that format in brief. A prompt has three fields, and each has its own job.

## integrated_multimodal_description

One paragraph per shot, describing picture and sound together in the order they happen.

- The first shot begins `[Shot 1]`, then names the visual style and the opening framing, for example `[Shot 1] Live-action, cinematic, a medium-wide shot frames ...`.
- Each later shot begins with its number and the time of the cut, written as minutes, seconds and milliseconds: `[Shot 2] At 00:03.500, the camera cuts to ...`. Cut times increase and stay inside the clip.
- Describe what the subject looks like, what it does and in what order, and the light and the place. Be concrete: a viewer should be able to picture the frame.
- Write the camera into the sentence as a motion type with an amplitude and a speed, for example `The camera pushes in with small amplitude at slow speed toward her face.` The motion types are Zoom, Push, Pan, Truck, Tilt, Pedestal, Arc, Tracking, Static, Shake, POV and Roll.
- People who speak are marked `(S1)`, `(S2)` where they are introduced. A spoken line is written where it is spoken, inside `<d>` and `</d>`, starting with the language in square brackets, and word for word in its original language: `the woman (S1) says, <d>[Japanese] おはよう</d>`. A narrator who is not in the picture `says in an off-screen voiceover`.
- Text visible in the picture is quoted word for word inside English double quotes.
- Sounds that belong to the action (footsteps, a door, rain on an umbrella) are described here, at the moment they happen.

## overall_soundscape

One to four sentences on the ambient sound of the whole clip: the room or the outdoors, the weather, the crowd, the general acoustic.

## non_diegetic_music

One to three sentences on music that is not part of the scene: genre, instruments, tempo, mood. Write `N/A` when there is none.

## General

- Descriptions are in English. Only spoken lines, lyrics and visible text keep their original language.
- A clip is 4 to 15 seconds. A clip that goes from a given first picture to a given last picture is normally a single shot.
