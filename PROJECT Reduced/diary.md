__**Final Year project diary**__

**Wednesday 05/11/25 - Extensive Research**
Conducted research by referring to similar examples relating to the project to find what is the best method to implement the project.  through this i found that my prior understanding of how leaflet worked was flawed and that i was imagining it in a maven architecture perspective as opposed to an offline web application app. I have since found examples of where my project could potentially be written primarily in javascript. More research was done in regards to how PMTiles functions and how they work in a system. So far i have managed to find where to get tiles from, however they were not detailed enough for my project so i will have to find a better source for it. Further research in general is required and changes may need to be made to the project plan to reflect these changes.

**Friday 07/11/25 - First prototype/proof of concept**
As the interim report draws closer its a good idea to begin the stages of implementing my project by first making a proof of concept in a different branch of my repository. The PoC will be just a visualising of the map by itself to establish my knowledge of using tile technologies.

**Saturday 29/11/25 - Prototype has issues with map loading**
So far most of the PoC has been finished however, the data meant to be displayed on the map does is not visible. The map UI including the zoom bar is visible and the cursor does change dragging the screen which means most of the functionality is working.

**Sunday 30/11/25 - Map loading issue fixed**
The map data not loading was due to a tiny file referencing error e.g.(../src/index.html) where I forgot to put the correct file path for the code to find the link embedded in the html file. The map now loads and works as intended for the proof of concept. However there is a lot of unused code in my css file from following guides online on how to use leaflet so the next step may be to refactor it to keep the code relevant.

**Sunday 12/01/26 - Machine Learning Research**
To increase the complexity of my final project i am looking to add predictive machine learning to visualise population density. Now that my proof of concept is finished i have a foundation to implement aspects into it. So far it looks like i will have to formulate an equation that takes into account things like city proximity, road density, building size and potentially census data.

PoC - Proof of Concept