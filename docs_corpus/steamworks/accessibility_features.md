---
title: Accessibility Features
url: https://partner.steamgames.com/doc/accessibility_features
category: features
source: Steamworks Documentation (Valve Corporation)
retrieved: 2026-12-11
---

# Accessibility Features

Steam now supports the display of accessibility features for games making it easier for players to find games they want to play that meet their needs and interests. Developers can now indicate which accessibility features they support, and these will be displayed on the Steam store page for those games. Additionally, players can specifically search for games that support these features.

## Store Page Display

The Accessibility options that the developer indicates are available for their game are displayed on the side of the store page. By default, it's collapsed:

But it can be expanded to view the features broken out into categories:

## Store Search

Players can search for games that have accessibility features enabled:

## The Accessibility Feature Wizard

Accessibility features can be indicated by using the Accessibility Feature Wizard under the store page Basic Info tab.

The wizard will walk through a series of questions to identify which accessibility features your game supports.

## Accessibility Features

## Gameplay:

- **Adjustable Difficulty**: Players can adjust gameplay difficulty.
- **Save Anytime**: Players can save gameplay using both automatic and manual saves. Saving can be performed at any point in the game.

## Audio:

- **Custom Volume Controls**: Players can adjust the volume of the audio. Different types of audio can be muted independently from each other.
- **Narrated Game Menus**: Players can listen to game menus with narrated audio.
- **Stereo Sound**: Players can identify how far to the left or right sounds are coming from.
- **Surround Sound**: Players can identify how far in any direction sounds are coming from.
- **Captions**: Captions are available for non-dialog audio for players that are deaf or hard of hearing.

## Visual:

- **Adjustable Text Size**: Players can adjust text size. (In-game text, menu text, character dialog text, subtitle text)
- **Subtitle Options**: Players have options to customize the display of subtitles for all spoken content and essential audio information.
- **Color Alternatives**: Gameplay doesn't rely on colors to communicate important information, or players have an option to adjust colors used for distinguishing information.
- **Contrast Controls**: Contrast is adjustable, such as by changing foreground and background colors, highlighting foreground elements, enabling a dark or light mode, or adjusting display contrast.
- **Camera Comfort**: Players have an option to adjust or disable uncomfortable camera movement such as screen shaking, camera bob, or motion blur, or the game doesn't feature these effects.
- **Playable without Vision**: Players can play the game fully without ever being able to see the screen. Either your game is designed around gameplay that doesn't require vision (e.g. sound), or your support for screen readers or narration is complete enough to experience the entire game.

## Input:

- **Keyboard Only Option**: Players can play the game with just a keyboard and no other additional input mechanisms such as a mouse or controller.
- **Mouse Only Option**: Players can play the game with just a mouse and no other additional input mechanisms such as a keyboard or controller.
- **Touch Only Option**: Players can play the game with just touch controls and no other additional input mechanisms such as a mouse, keyboard or controller.
- **Playable without Quick Time Events**: Players have an option to adjust gameplay to not require precisely timed button presses ("quick time events") or gameplay does not require such button presses.
- **Playable at Your Own Pace**: Players can take as long as they need for any input, or inputs that require specific timing can be disabled or skipped. For example, this might apply to a turn-based game with no time limits for taking turns, or a visual novel with no timing elements.
- **Chat Text-to-speech**: Text chat can be narrated out loud in real time.
- **Chat Speech-to-text**: Voice chat can be read as a text transcript in real time.

## Gameplay

## Adjustable Difficulty

#### Why is this tag important to players?

Difficulty settings allow players to match their experience to their abilities and preferences. For example, difficulty designed to be engaging for a player with full mobility might be frustrating for a player with limited mobility. Players can look for this tag to know they can adjust their experience accordingly.

#### Recommendations

- If possible, provide granular controls over difficulty settings. For example, an FPS might allow adjusting enemy health, aim assist, one-hit kills, or invulnerability.
- When providing preset difficulty levels (easy, medium, hard, etc.) explain the difference between the levels.

## Save Anytime

#### Why is this tag important to players?

Players may need to be able to safely stop playing at any time. Players can look for this tag to know that they won't lose significant progress if interrupted.

#### Recommendations

- Let players save at any time, except during loading, or if loading the save would cause game-breaking scenarios.
- Allow both manual saving and auto-saving, and use separate save slots for both types of saves. Don't have auto-saves overwrite manual saves.

## Audio

## Custom Volume Controls

#### Why is this tag important to players?

Players may need to reduce distracting sounds so that they can focus on sounds that they need to hear. Players can look for this tag to know that they can adjust the relative levels of different types of sound in the game.

#### Recommendations

- Provide separate volume controls for music, sound effects, ambient audio, and character speech.
- The more distinct volume controls you can provide, the better. For example, consider separate sliders for active sound effects (those critical to gameplay like footsteps or gunshots) and background sound effects (like traffic noise or background speech).

## Narrated Game Menus

#### Why is this tag important to players?

Players with low vision may rely on narration to interact with menus. Players can look for this tag to know that they can understand and use game menus without seeing the text.

#### Recommendations

- Either expose your UI tree to screen readers (for example, through Microsoft UI Automation) or provide narration for all game menus and notifications.
- Narrate headings and subheadings, provide alt text for non-decorative images, and narrate the name, role and state of interactive elements (for example "Volume, slider, 60%")
- Whenever context changes, such as switching between screens, narrate the new context. This includes user-initiated changes such as switching tabs, and game-initiated changes like leaving a loading screen.
- Allow users to enable narration as soon as possible when launching the game for the first time, or start with it enabled and allow users to disable it.

## Stereo Sound

#### Why is this tag important to players?

Players can look for this tag to know that they can tell whether sounds came from the left or right of the player.

#### Recommendations

- For sounds that have an in-game location, adjust the left and right channels to indicate their relative position to the player.
- For critical gameplay sounds, consider also providing an option for a visual indicator as to the direction the sound came from.

## Surround Sound

#### Why is this tag important to players?

Players can look for this tag to know that they can tell what direction a sound came from, in any direction including above, below, behind and ahead.

#### Recommendations

- For sounds that have an in-game location, output spatial audio channels to indicate their relative position to the player.
- For critical gameplay sounds, consider also providing an option for a visual indicator as to the direction the sound came from.

## Captions

#### Why is this tag important to players?

Players can look for this tag to know that they can see on-screen text describing non-dialog audio, such as sound effects like footsteps or gunshots.

#### Recommendations

- Provide captions for all non-speech sounds, like background music and sound effects.
- Provide contextual information for speech that would otherwise only be available through audio, like tone or who is speaking.
- For critical gameplay sounds, consider also providing an option for a visual indicator as to the direction the sound came from.

## Visual

## Adjustable Text Size

#### Why is this tag important to players?

Increasing text size is useful both for players with low vision and players playing on a larger or further-away screen. Players can look for this tag to know that they can adjust the size of menu and HUD text so that they can read it clearly.

#### Recommendations

- Either provide a large default text size, or allow users to increase it.
- Allow scaling text up to at least 38 pixels tall at 1080p or 76 pixels tall at 4k.

## Subtitle Options

#### Why is this tag important to players?

Basic subtitle support can be insufficient for players with impaired vision. Providing options for background opacity, text color and size can allow players to customize the subtitles for their comfort. Players can look for this tag to know that they can enable clear, readable subtitles for all dialog.

#### Recommendations

- Identify who is speaking in subtitles.
- Avoid intersecting HUD elements with subtitles, either behind or over.
- Use a readable sans-serif font.
- Provide the option for a background container, with adjustable opacity.
- Provide options for scaling the size of subtitle text, separately from UI text.

## Color Alternatives

#### Why is this tag important to players?

Not all players see color the same way, and colors cannot always be relied upon to communicate gameplay features. Players can look for this tag to know that they will not be required to use color to distinguish between gameplay elements, or that they can change which colors are used.

#### Recommendations

- Avoid using color as the only way to differentiate important information. Provide other ways, such as shape, patterns, icons or text.
- If color is unavoidable, provide options for changing the colors used.
- Don't rely on full-screen filters. If you provide preset modes for e.g. red/green colorblindness, also provide the ability to pick specific colors for each element.

## Contrast Controls

#### Why is this tag important to players?

Different levels of contrast are appropriate for different players. Some players need higher contrast to distinguish between foreground and background elements, while some users need lower contrast to prevent eye pain. Players can look for this tag to know that they can adjust contrast to their comfort.

#### Recommendations

- Allow enabling and disabling high contrast modes during gameplay, so that visually disruptive contrast changes can be turned off or on temporarily.
- Provide different levels of contrast controls so that players can find the right amount of contrast for their needs.

## Camera Comfort

#### Why is this tag important to players?

Camera effects such as screen shake, motion blur and camera bob can cause discomfort or harm to some players. Players can look for this tag to know that they will be able to adjust or disable these effects.

#### Recommendations

- If your game has player-controlled camera movement, allow players to adjust the speed of that movement.
- The following effects are examples of things that can cause discomfort:
  - Screen shake
  - Motion blur
  - Camera bob/sway
  - Taking control of the camera away, e.g. automatically pointing the camera at a point of interest
- Allow players to adjust the intensity of these effects or disable them entirely

## Playable without Vision

#### Why is this tag important to players?

Some visually impaired players are able to use accessibility features like Narrated Game Menus to play games that are playable with partial vision, but many of those games are not playable for players with no vision. Blind players can look for this tag to know that they will be able to play the game without being able to see any gameplay elements.

#### Recommendations

- If your core gameplay is text-based, make use of narration or support screen reader APIs so that it can be experienced without vision.
- If menus are narrated but core gameplay still requires sight, do not apply this tag.

## Input

## Keyboard Only Option

#### Why is this tag important to players?

Players might prefer to use only a keyboard, or are using accessibility tools that map to keyboard inputs. Players can look for this tag to know that they can play the game using only keyboard inputs.

#### Recommendations

- Support binding all actions to keyboard inputs, including camera movements.

## Mouse Only Option

#### Why is this tag important to players?

Players might prefer to use only a mouse, or are using accessibility tools that map to mouse inputs. Players can look for this tag to know that they can play the game using only mouse inputs.

#### Recommendations

- Provide ways to interact with the game using only the mouse, such as on-screen controls, or movement based on clicking.

## Touch Only Option

#### Why is this tag important to players?

Players might prefer to use only touch inputs, such as a touchpad or touchscreen. Players can look for this tag to know that they can play the game using only touch inputs.

#### Recommendations

- Provide ways to interact with the game using only touch inputs, such as on-screen controls, or movement based on touch.

## Playable without Quick Time Events

#### Why is this tag important to players?

Quick time events, which require a sequence of precisely-timed button presses or button mashing, can be uncomfortable or impossible for players. Players can look for this tag to know that they can play without being required to perform these actions.

#### Recommendations

- Give players a way to avoid needing to perform quick time events, such as an option to disable them, or avoid using them entirely.
- If button mashing is required for an input, give an option to hold the input instead.

## Playable at Your Own Pace

#### Why is this tag important to players?

Some players are not able to quickly perform inputs, or may be uncomfortable with many precise inputs. Players can look for this tag to know that they can take as long as they need for each button press.

#### Recommendations

- If your core gameplay doesn't require reactions or precise timing, don't introduce time limits. Allow players to take as long as they need for each action.
- When possible, avoid putting timers on narrative text or dialogue choices. Players can take different amounts of time to read and process and can be excluded from your game if they can't take their time to understand the text.

## Chat Text-to-speech

#### Why is this tag important to players?

Social experiences such as text chat in a game can be unavailable for players with low vision. Players can look for this tag to know that they can have text chat narrated for them.

#### Recommendations

- Provide options for narrating both text chat and canned responses (such as "Good job!")
- Provide volume options for text-to-speech that are separate from other game sounds.

## Chat Speech-to-text

#### Why is this tag important to players?

Social experiences such as voice chat in a game can be unavailable for players with hearing impairment. Players can look for this tag to know that they can have voice chat transcribed to text for them.

#### Recommendations

- Provide options for transcribing all player-to-player voice chat in real-time.
- Show transcribed voice chat in the same on-screen location as text chat so that they can be read together.
