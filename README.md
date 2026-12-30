# Neuron segmentation of a LICONN mouse-cortex volume

**Author:** Luojie Huang

An affinity-based neuron segmentation pipeline for the LICONN expansion-microscopy mouse-cortex volume
(`ai-hhmi/mouse_cortex`), built for the take-home assignment in `task.md`. A pretrained model predicts affinities
blockwise with Volara, Volara post-processing turns them into a segmentation, and `metrics.py` scores it on the
annotated box.

<p align="center"><img src="docs/teaser.gif" width="420" alt="Rotating 3D view of the 300 largest predicted neurons in the whole volume, with the GT box outlined in white"></p>
<p align="center"><em>The 300 largest predicted neurons in the whole volume, with the annotated box outlined.</em></p>

**Result on the whole GT box:** VOI 2.104 (split 1.12, merge 0.99), ARAND 0.206, ARI 0.764, PQ 0.428, ERL 2.05 µm.

| | |
|---|---|
| Results and decisions | [RESULTS.md](RESULTS.md) |
| Time log | [TIME_LOG.md](TIME_LOG.md) |
| Walkthrough notebook | [main.ipynb](main.ipynb) |
| Neuroglancer views (open in any browser) | [2D review](https://neuroglancer-demo.appspot.com/#!%7B%22dimensions%22%3A%7B%22z%22%3A%5B8e-09%2C%22m%22%5D%2C%22y%22%3A%5B8e-09%2C%22m%22%5D%2C%22x%22%3A%5B8e-09%2C%22m%22%5D%7D%2C%22layers%22%3A%5B%7B%22type%22%3A%22image%22%2C%22source%22%3A%5B%7B%22url%22%3A%22zarr3%3A%2F%2Fhttps%3A%2F%2Fhuggingface.co%2Fdatasets%2Fai-hhmi%2Fmouse_cortex%2Fresolve%2Ffeb3423904de67b09a991bef54ed1031df07b36b%2FExM_Mouse_Cortex.zarr%2Fraw%2F%22%7D%5D%2C%22shader%22%3A%22%23uicontrol%20invlerp%20normalized%28range%3D%5B190%2C%20605%5D%29%5Cnvoid%20main%28%29%20%7B%20emitGrayscale%28normalized%28%29%29%3B%20%7D%22%2C%22name%22%3A%22raw%20%28native%2C%2025%20x%2010%20x%2010%20nm%29%22%7D%2C%7B%22type%22%3A%22image%22%2C%22source%22%3A%5B%7B%22url%22%3A%22zarr3%3A%2F%2Fhttps%3A%2F%2Fhuggingface.co%2Fdatasets%2FLHuang924%2Fliconn-segmentation-view%2Fresolve%2F00bbd33123efc6c22f16da1e3922fb669361c0fa%2Fliconn10f.zarr%2Faffs_short%2F%22%2C%22transform%22%3A%7B%22outputDimensions%22%3A%7B%22c%5E%22%3A%5B1.0%2C%22%22%5D%2C%22z%22%3A%5B8e-09%2C%22m%22%5D%2C%22y%22%3A%5B8e-09%2C%22m%22%5D%2C%22x%22%3A%5B8e-09%2C%22m%22%5D%7D%7D%7D%5D%2C%22shader%22%3A%22%23uicontrol%20invlerp%20normalized%28range%3D%5B0%2C%20255%5D%29%5Cnvoid%20main%28%29%20%7B%5Cn%20%20%2F%2F%20short-range%20affinities%2C%20RGB%20%3D%20neighbour%20along%20%28x%2C%20y%2C%20z%29%3B%20dark%20%3D%20boundary%5Cn%20%20emitRGB%28vec3%28normalized%28getDataValue%282%29%29%2C%20normalized%28getDataValue%281%29%29%2C%20normalized%28getDataValue%280%29%29%29%29%3B%5Cn%7D%22%2C%22opacity%22%3A1.0%2C%22name%22%3A%22affinities%20%28short-range%20RGB%29%22%2C%22visible%22%3Afalse%7D%2C%7B%22type%22%3A%22segmentation%22%2C%22source%22%3A%5B%7B%22url%22%3A%22zarr3%3A%2F%2Fhttps%3A%2F%2Fhuggingface.co%2Fdatasets%2FLHuang924%2Fliconn-segmentation-view%2Fresolve%2F00bbd33123efc6c22f16da1e3922fb669361c0fa%2Fconsensus10f.zarr%2Fsegmentation%2F%22%7D%2C%22precomputed%3A%2F%2Fhttps%3A%2F%2Fhuggingface.co%2Fdatasets%2FLHuang924%2Fliconn-segmentation-view%2Fresolve%2F00bbd33123efc6c22f16da1e3922fb669361c0fa%2Fconsensus10f.zarr%2Fsegmentation_meshes%22%5D%2C%22selectedAlpha%22%3A0.4%2C%22segments%22%3A%5B%5D%2C%22name%22%3A%22segmentation%22%7D%2C%7B%22type%22%3A%22segmentation%22%2C%22source%22%3A%5B%7B%22url%22%3A%22zarr3%3A%2F%2Fhttps%3A%2F%2Fhuggingface.co%2Fdatasets%2FLHuang924%2Fliconn-segmentation-view%2Fresolve%2F00bbd33123efc6c22f16da1e3922fb669361c0fa%2Fliconn10f.zarr%2Fgt_8nm%2F%22%7D%2C%22precomputed%3A%2F%2Fhttps%3A%2F%2Fhuggingface.co%2Fdatasets%2FLHuang924%2Fliconn-segmentation-view%2Fresolve%2F00bbd33123efc6c22f16da1e3922fb669361c0fa%2Fliconn10f.zarr%2Fgt_8nm_meshes%22%5D%2C%22selectedAlpha%22%3A0.4%2C%22segments%22%3A%5B%5D%2C%22name%22%3A%22ground%20truth%20%288%20nm%29%22%2C%22visible%22%3Afalse%7D%5D%2C%22layout%22%3A%224panel%22%2C%22position%22%3A%5B356.5%2C665.0%2C665.0%5D%2C%22crossSectionScale%22%3A1.0%7D), [3D, GT box](https://neuroglancer-demo.appspot.com/#!%7B%22dimensions%22%3A%7B%22z%22%3A%5B8e-09%2C%22m%22%5D%2C%22y%22%3A%5B8e-09%2C%22m%22%5D%2C%22x%22%3A%5B8e-09%2C%22m%22%5D%7D%2C%22layers%22%3A%5B%7B%22type%22%3A%22segmentation%22%2C%22source%22%3A%5B%7B%22url%22%3A%22zarr3%3A%2F%2Fhttps%3A%2F%2Fhuggingface.co%2Fdatasets%2FLHuang924%2Fliconn-segmentation-view%2Fresolve%2F00bbd33123efc6c22f16da1e3922fb669361c0fa%2Fconsensus10f.zarr%2Fsegmentation%2F%22%7D%2C%7B%22url%22%3A%22precomputed%3A%2F%2Fhttps%3A%2F%2Fhuggingface.co%2Fdatasets%2FLHuang924%2Fliconn-segmentation-view%2Fresolve%2F00bbd33123efc6c22f16da1e3922fb669361c0fa%2Fconsensus10f.zarr%2Fsegmentation_meshes_gtbox%22%7D%5D%2C%22segments%22%3A%5B%2285983269%22%2C%22188744538%22%2C%22377487464%22%2C%22381681779%22%2C%22492830951%22%2C%22497026279%22%2C%22511705162%22%2C%22513802605%22%2C%22520093707%22%2C%22528482391%22%2C%22622854617%22%2C%22645923064%22%2C%22648020902%22%2C%22652215773%22%2C%22664797228%22%2C%22824181451%22%2C%22985661956%22%2C%22998244430%22%2C%221002439382%22%2C%221017118736%22%2C%221237319785%22%2C%221296040109%22%2C%221461715164%22%2C%221526727338%22%2C%221858076738%22%2C%221908408421%22%2C%221973420127%22%2C%222097152328%22%2C%222514485323%22%2C%222564817377%22%2C%222592079882%22%2C%222933915667%22%2C%223374318659%22%2C%226431965552%22%2C%226431965559%22%2C%226431965649%22%2C%226431965659%22%2C%226431965709%22%5D%2C%22segmentColors%22%3A%7B%22664797228%22%3A%22%23f23c3c%22%2C%22381681779%22%3A%22%23f2573c%22%2C%22188744538%22%3A%22%23f2733c%22%2C%222592079882%22%3A%22%23f28e3c%22%2C%221973420127%22%3A%22%23f2a93c%22%2C%22511705162%22%3A%22%23f2c43c%22%2C%22648020902%22%3A%22%23f2e03c%22%2C%2285983269%22%3A%22%23e9f23c%22%2C%221237319785%22%3A%22%23cdf23c%22%2C%222097152328%22%3A%22%23b2f23c%22%2C%221526727338%22%3A%22%2397f23c%22%2C%223374318659%22%3A%22%237cf23c%22%2C%221461715164%22%3A%22%2360f23c%22%2C%22652215773%22%3A%22%2345f23c%22%2C%226431965709%22%3A%22%233cf24e%22%2C%221296040109%22%3A%22%233cf269%22%2C%222564817377%22%3A%22%233cf2a0%22%2C%221017118736%22%3A%22%233cf2bb%22%2C%22497026279%22%3A%22%233cf2d6%22%2C%22622854617%22%3A%22%233cf2f2%22%2C%22492830951%22%3A%22%233cd6f2%22%2C%22645923064%22%3A%22%233cbbf2%22%2C%221002439382%22%3A%22%233ca0f2%22%2C%22377487464%22%3A%22%233c85f2%22%2C%222933915667%22%3A%22%233c69f2%22%2C%226431965659%22%3A%22%233c4ef2%22%2C%22824181451%22%3A%22%23453cf2%22%2C%22513802605%22%3A%22%23603cf2%22%2C%22520093707%22%3A%22%237c3cf2%22%2C%222514485323%22%3A%22%23973cf2%22%2C%226431965552%22%3A%22%23b23cf2%22%2C%226431965559%22%3A%22%23cd3cf2%22%2C%221908408421%22%3A%22%23e93cf2%22%2C%226431965649%22%3A%22%23f23ce0%22%2C%221858076738%22%3A%22%23f23cc4%22%2C%22985661956%22%3A%22%23f23c8e%22%2C%22998244430%22%3A%22%23f23c73%22%2C%22528482391%22%3A%22%23f23c57%22%7D%2C%22name%22%3A%22prediction%22%7D%2C%7B%22type%22%3A%22segmentation%22%2C%22source%22%3A%5B%7B%22url%22%3A%22zarr3%3A%2F%2Fhttps%3A%2F%2Fhuggingface.co%2Fdatasets%2FLHuang924%2Fliconn-segmentation-view%2Fresolve%2F00bbd33123efc6c22f16da1e3922fb669361c0fa%2Fliconn10f.zarr%2Fgt_8nm%2F%22%7D%2C%7B%22url%22%3A%22precomputed%3A%2F%2Fhttps%3A%2F%2Fhuggingface.co%2Fdatasets%2FLHuang924%2Fliconn-segmentation-view%2Fresolve%2F00bbd33123efc6c22f16da1e3922fb669361c0fa%2Fliconn10f.zarr%2Fgt_8nm_meshes%22%7D%5D%2C%22segments%22%3A%5B%222%22%2C%224%22%2C%225%22%2C%228%22%2C%2210%22%2C%2211%22%2C%2212%22%2C%2213%22%2C%2222%22%2C%2225%22%2C%2230%22%2C%2234%22%2C%2235%22%2C%2238%22%2C%2240%22%2C%2242%22%2C%2250%22%2C%2252%22%2C%2299%22%2C%22101%22%2C%22105%22%2C%22155%22%2C%22157%22%2C%22160%22%2C%22162%22%2C%22201%22%2C%22202%22%2C%22212%22%2C%22215%22%2C%22226%22%2C%22285%22%2C%22296%22%2C%22301%22%2C%22347%22%2C%22366%22%2C%22392%22%2C%22410%22%2C%22500%22%2C%22521%22%2C%22554%22%5D%2C%22segmentColors%22%3A%7B%222%22%3A%22%23f23c3c%22%2C%22500%22%3A%22%23f2573c%22%2C%2222%22%3A%22%23f2733c%22%2C%2235%22%3A%22%23f28e3c%22%2C%2234%22%3A%22%23f2a93c%22%2C%22105%22%3A%22%23f2c43c%22%2C%2211%22%3A%22%23f2e03c%22%2C%22157%22%3A%22%23e9f23c%22%2C%225%22%3A%22%23cdf23c%22%2C%2225%22%3A%22%23b2f23c%22%2C%22155%22%3A%22%2397f23c%22%2C%22296%22%3A%22%237cf23c%22%2C%2212%22%3A%22%2360f23c%22%2C%228%22%3A%22%2345f23c%22%2C%224%22%3A%22%233cf24e%22%2C%22554%22%3A%22%233cf269%22%2C%2250%22%3A%22%233cf285%22%2C%2242%22%3A%22%233cf2a0%22%2C%22212%22%3A%22%233cf2bb%22%2C%22301%22%3A%22%233cf2d6%22%2C%2238%22%3A%22%233cf2f2%22%2C%2230%22%3A%22%233cd6f2%22%2C%22285%22%3A%22%233cbbf2%22%2C%2299%22%3A%22%233ca0f2%22%2C%22162%22%3A%22%233c85f2%22%2C%2252%22%3A%22%233c69f2%22%2C%22101%22%3A%22%233c4ef2%22%2C%22160%22%3A%22%23453cf2%22%2C%22392%22%3A%22%23603cf2%22%2C%22202%22%3A%22%237c3cf2%22%2C%2240%22%3A%22%23973cf2%22%2C%22366%22%3A%22%23b23cf2%22%2C%2210%22%3A%22%23cd3cf2%22%2C%22201%22%3A%22%23e93cf2%22%2C%22215%22%3A%22%23f23ce0%22%2C%22410%22%3A%22%23f23cc4%22%2C%2213%22%3A%22%23f23ca9%22%2C%22347%22%3A%22%23f23c8e%22%2C%22226%22%3A%22%23f23c73%22%2C%22521%22%3A%22%23f23c57%22%7D%2C%22name%22%3A%22ground%20truth%22%7D%5D%2C%22layout%22%3A%7B%22type%22%3A%22row%22%2C%22children%22%3A%5B%7B%22layers%22%3A%5B%22prediction%22%5D%2C%22layout%22%3A%223d%22%2C%22type%22%3A%22viewer%22%7D%2C%7B%22layers%22%3A%5B%22ground%20truth%22%5D%2C%22layout%22%3A%223d%22%2C%22type%22%3A%22viewer%22%7D%5D%7D%2C%22showSlices%22%3Afalse%2C%22showDefaultAnnotations%22%3Afalse%2C%22position%22%3A%5B356.5%2C665.0%2C665.0%5D%2C%22projectionScale%22%3A1000.0%2C%22projectionOrientation%22%3A%5B0.30000001192092896%2C0.3499999940395355%2C0.10000000149011612%2C0.8799999952316284%5D%7D), [3D, whole volume](https://neuroglancer-demo.appspot.com/#!%7B%22dimensions%22%3A%7B%22z%22%3A%5B8e-09%2C%22m%22%5D%2C%22y%22%3A%5B8e-09%2C%22m%22%5D%2C%22x%22%3A%5B8e-09%2C%22m%22%5D%7D%2C%22layers%22%3A%5B%7B%22type%22%3A%22segmentation%22%2C%22source%22%3A%5B%7B%22url%22%3A%22zarr3%3A%2F%2Fhttps%3A%2F%2Fhuggingface.co%2Fdatasets%2FLHuang924%2Fliconn-segmentation-view%2Fresolve%2F00bbd33123efc6c22f16da1e3922fb669361c0fa%2Fconsensus10f.zarr%2Fsegmentation%2F%22%7D%2C%7B%22url%22%3A%22precomputed%3A%2F%2Fhttps%3A%2F%2Fhuggingface.co%2Fdatasets%2FLHuang924%2Fliconn-segmentation-view%2Fresolve%2F00bbd33123efc6c22f16da1e3922fb669361c0fa%2Fconsensus10f.zarr%2Fsegmentation_meshes%22%7D%5D%2C%22segments%22%3A%5B%2214681007%22%2C%2218874369%22%2C%2225165923%22%2C%2229361311%22%2C%2241943145%22%2C%2241943926%22%2C%2246138436%22%2C%2250331664%22%2C%2250331998%22%2C%2252429025%22%2C%2254526067%22%2C%2260818168%22%2C%2275497484%22%2C%2281789893%22%2C%2285983269%22%2C%2285983561%22%2C%2294372634%22%2C%2294372636%22%2C%2296469100%22%2C%22100663355%22%2C%22102760506%22%2C%22119537698%22%2C%22125830089%22%2C%22142606446%22%2C%22144703522%22%2C%22146801128%22%2C%22157286526%22%2C%22161480707%22%2C%22163578600%22%2C%22169869733%22%2C%22186647442%22%2C%22188744538%22%2C%22195035174%22%2C%22205520912%22%2C%22205521852%22%2C%22209715280%22%2C%22218104089%22%2C%22228589602%22%2C%22232783981%22%2C%22234881399%22%2C%22236978728%22%2C%22253755502%22%2C%22253755604%22%2C%22257950844%22%2C%22262144948%22%2C%22264241153%22%2C%22270532609%22%2C%22274727533%22%2C%22281019346%22%2C%22287310309%22%2C%22297796537%22%2C%22308282211%22%2C%22312476006%22%2C%22320864997%22%2C%22333447640%22%2C%22348127902%22%2C%22348128544%22%2C%22350225096%22%2C%22356516021%22%2C%22367002252%22%2C%22371195919%22%2C%22373293425%22%2C%22377487464%22%2C%22379585349%22%2C%22381681779%22%2C%22387973441%22%2C%22387973888%22%2C%22390070648%22%2C%22392167429%22%2C%22402653305%22%2C%22406847587%22%2C%22406847588%22%2C%22434110948%22%2C%22450887878%22%2C%22452985632%22%2C%22467664902%22%2C%22482344973%22%2C%22490734044%22%2C%22492830951%22%2C%22497026279%22%2C%22503317137%22%2C%22505413696%22%2C%22511705162%22%2C%22513802605%22%2C%22520093697%22%2C%22520093707%22%2C%22528482353%22%2C%22528482391%22%2C%22532676622%22%2C%22536872064%22%2C%22562036758%22%2C%22562036827%22%2C%22566231124%22%2C%22578814966%22%2C%22580912476%22%2C%22622854617%22%2C%22643825715%22%2C%22645923064%22%2C%22648020902%22%2C%22652215773%22%2C%22656409461%22%2C%22658505745%22%2C%22660603065%22%2C%22664797228%22%2C%22666894931%22%2C%22671089549%22%2C%22671089730%22%2C%22685769437%22%2C%22721420374%22%2C%22727711857%22%2C%22750780438%22%2C%22769654906%22%2C%22778043821%22%2C%22801112539%22%2C%22801113174%22%2C%22817889322%22%2C%22819986834%22%2C%22824181451%22%2C%22830472291%22%2C%22832569970%22%2C%22834666718%22%2C%22838860818%22%2C%22838861988%22%2C%22870318802%22%2C%22882901249%22%2C%22905970333%22%2C%22908066931%22%2C%22910163969%22%2C%22912261172%22%2C%22931135624%22%2C%22939524843%22%2C%22939524922%22%2C%22979370138%22%2C%22983564911%22%2C%22985661956%22%2C%22987758714%22%2C%22998244430%22%2C%221002439382%22%2C%221010827769%22%2C%221012924423%22%2C%221017118736%22%2C%221042284555%22%2C%221042284601%22%2C%221069547650%22%2C%221071644695%22%2C%221094713712%22%2C%221101005542%22%2C%221105199773%22%2C%221203765458%22%2C%221205862479%22%2C%221212153911%22%2C%221212154413%22%2C%221231028302%22%2C%221237319785%22%2C%221241514945%22%2C%221243611137%22%2C%221243611299%22%2C%221249903061%22%2C%221272972389%22%2C%221289748626%22%2C%221296040109%22%2C%221296040700%22%2C%221321205854%22%2C%221323303027%22%2C%221342177331%22%2C%221342177513%22%2C%221348469572%22%2C%221375731726%22%2C%221377829941%22%2C%221457520793%22%2C%221459618295%22%2C%221461715164%22%2C%221468006463%22%2C%221484783641%22%2C%221491075879%22%2C%221493173222%22%2C%221526727338%22%2C%221541407013%22%2C%221543504931%22%2C%221572865178%22%2C%221598029976%22%2C%221600127522%22%2C%221625292801%22%2C%221627390346%22%2C%221688207366%22%2C%221757413509%22%2C%221761607777%22%2C%221763704906%22%2C%221767899173%22%2C%221778385676%22%2C%221788870666%22%2C%221790968058%22%2C%221799356773%22%2C%221826619873%22%2C%221828717159%22%2C%221832911643%22%2C%221858076738%22%2C%221908408421%22%2C%221939865777%22%2C%221973420127%22%2C%222090860994%22%2C%222097152328%22%2C%222116026448%22%2C%222126512829%22%2C%222128609284%22%2C%222130706503%22%2C%222130706765%22%2C%222139095767%22%2C%222153775258%22%2C%222153775356%22%2C%222155872665%22%2C%222160066667%22%2C%222176844655%22%2C%222204107475%22%2C%222229272776%22%2C%222233466984%22%2C%222235564177%22%2C%222296381945%22%2C%222296382195%22%2C%222472542211%22%2C%222493513749%22%2C%222497708633%22%2C%222512388778%22%2C%222514485323%22%2C%222531262492%22%2C%222560623897%22%2C%222564817377%22%2C%222566914164%22%2C%222566914583%22%2C%222589983066%22%2C%222592079882%22%2C%222592080034%22%2C%222594177993%22%2C%222619342909%22%2C%222883584123%22%2C%222887778343%22%2C%222933915667%22%2C%222959081539%22%2C%222961179301%22%2C%222988441721%22%2C%222992636643%22%2C%223053454192%22%2C%223087008026%22%2C%223349152069%22%2C%223351249308%22%2C%223353346420%22%2C%223374317612%22%2C%223374318659%22%2C%223376414762%22%2C%223399483598%22%2C%223405775524%22%2C%223433038196%22%2C%223856662896%22%2C%223886022727%22%2C%223888120676%22%2C%223890217334%22%2C%224443865347%22%2C%224473225231%22%2C%224542431263%22%2C%225056233625%22%2C%226431965221%22%2C%226431965427%22%2C%226431965524%22%2C%226431965526%22%2C%226431965527%22%2C%226431965539%22%2C%226431965551%22%2C%226431965552%22%2C%226431965553%22%2C%226431965555%22%2C%226431965560%22%2C%226431965583%22%2C%226431965586%22%2C%226431965588%22%2C%226431965602%22%2C%226431965603%22%2C%226431965604%22%2C%226431965634%22%2C%226431965644%22%2C%226431965649%22%2C%226431965650%22%2C%226431965651%22%2C%226431965653%22%2C%226431965656%22%2C%226431965657%22%2C%226431965658%22%2C%226431965659%22%2C%226431965666%22%2C%226431965670%22%2C%226431965684%22%2C%226431965686%22%2C%226431965691%22%2C%226431965701%22%2C%226431965702%22%2C%226431965709%22%2C%226431965710%22%2C%226431965716%22%2C%226431965722%22%2C%226431965723%22%2C%226431965728%22%5D%2C%22name%22%3A%22prediction%20%28whole%20volume%29%22%7D%2C%7B%22type%22%3A%22annotation%22%2C%22source%22%3A%5B%7B%22url%22%3A%22local%3A%2F%2Fannotations%22%2C%22transform%22%3A%7B%22outputDimensions%22%3A%7B%22z%22%3A%5B8e-09%2C%22m%22%5D%2C%22y%22%3A%5B8e-09%2C%22m%22%5D%2C%22x%22%3A%5B8e-09%2C%22m%22%5D%7D%7D%7D%5D%2C%22annotationColor%22%3A%22%23ffffff%22%2C%22annotations%22%3A%5B%7B%22type%22%3A%22axis_aligned_bounding_box%22%2C%22id%22%3A%22gt_box%22%2C%22pointA%22%3A%5B54.0%2C364.0%2C364.0%5D%2C%22pointB%22%3A%5B659.0%2C966.0%2C966.0%5D%7D%5D%2C%22name%22%3A%22GT%20box%22%7D%5D%2C%22layout%22%3A%223d%22%2C%22showSlices%22%3Afalse%2C%22showDefaultAnnotations%22%3Afalse%2C%22position%22%3A%5B432.5%2C665.0%2C665.0%5D%2C%22projectionScale%22%3A2100.0%2C%22projectionOrientation%22%3A%5B0.30000001192092896%2C0.3499999940395355%2C0.10000000149011612%2C0.8799999952316284%5D%7D) |
| All outputs, without running anything | [LHuang924/liconn-segmentation-view](https://huggingface.co/datasets/LHuang924/liconn-segmentation-view) (Hugging Face) |

## Repository layout

```
task.md  metrics.py  environment.yml   provided files, unchanged
config.yaml                            input paths (data, model)
main.ipynb                             runs the five steps in order and shows each output
setup/                                 download and environment scripts
pipeline/                              one script per step (01 to 05)
liconn_seg/                            the library the scripts use
studies/                               the checks and comparisons behind RESULTS.md
tests/                                 tests of the metric behavior
docs/                                  the README teaser
outputs/                               all results (not in git)
```

## Setup

```bash
conda env create -f environment.yml    # Python 3.12, torch 2.7.1 (CUDA 12.8), Volara
conda activate liconn-seg
bash setup/download.sh                 # data (353 MB), model (1.2 GB), third-party code at pinned commits
bash setup/setup_envs.sh               # optional: skeleton metrics, screenshots and the comparison environments
```

Tested on Ubuntu with one NVIDIA RTX A5500 (24 GB). Inference needs about 12 GB of GPU memory, everything else runs
on the CPU. To use data or a model downloaded elsewhere, edit `config.yaml`.

## Run

```bash
python pipeline/01_preprocess.py                                                     # 1 min
CUDA_VISIBLE_DEVICES=0 python pipeline/02_predict.py --fast                          # 26 min, one GPU
python pipeline/03_postprocess.py --out outputs/consensus10f.zarr --num-workers 32   # 39 min
python pipeline/04_evaluate.py outputs/consensus10f.zarr/segmentation/s0 --skeletons # under 1 min
python pipeline/05_view.py --seg outputs/consensus10f.zarr/segmentation --screenshots
python -m pytest tests -q
```

Or open `main.ipynb` from the repository root: it runs the same steps and skips any step whose output exists.

| Step | Script | What it does |
|---|---|---|
| 1 | `01_preprocess.py` | Rounds the voxel size to 25 × 10 × 10 nm and resamples the raw to the model's 8 nm grid (Fourier). |
| 2 | `02_predict.py --fast` | Blockwise affinity prediction with Volara over the whole volume, written to zarr with metadata. |
| 3 | `03_postprocess.py` | Fragment-graph mutex watershed on two block layouts, combined by FFN's split consensus (default). |
| 4 | `04_evaluate.py` | `metrics.py` scores on the whole GT box, plus filled VOI and skeleton metrics (ERL, merged pairs). |
| 5 | `05_view.py`, `05_view_3d.py`, `05_publish_view.py` | Local neuroglancer views, the public links (needs a Hugging Face login), and the teaser GIF (`05_publish_view.py gif`). |

**Notes**
- One GPU and one process are enough, as `task.md` expects. `--num-workers` only sets the number of CPU processes in
  step 3, and `--gpus` in step 2 exists for the scaling study.
- Every step resumes: Volara records finished blocks, so a rerun skips them (`--fresh` restarts prediction).
- The other post-processing methods compared in RESULTS.md: `03_postprocess.py --method voxel | stitch | fragments`.
- A fresh run reproduces the task metrics exactly. ERL and merged pairs can differ in the last digit (2.06 µm, 326),
  because step 4 rebuilds the GT skeletons.

## Studies

Each script in `studies/` answers one question from RESULTS.md, states it in its docstring, and writes its results
under `outputs/`. Run them from the repository root after the pipeline.

| Folder | Scripts | RESULTS.md section |
|---|---|---|
| `preprocessing/` | `audit_inputs.py` (checks of the provided data), `corner_artifact_test.py` (linear vs Fourier resampling) | 1 |
| `inference/` | `bench_inference.py` (basis of `--fast`), `context_test.sh` (context size), `tiling_test.py` (tile shift) | 1, 6 |
| `postprocessing/` | `exact_mws_crop.py`, `naive_blockwise.py`, `sweep_postprocess.py`, `sweep_cleanup.py` | 2 |
| | `size_rule_merge.py`, `fill_sweep.py`, `centre_consensus.py`, `merge_location.py`, `fair_blocks*.sh` with `mws_stitch_run.py` | 6 |
| `comparative/` | `d1_lsd.py`, `d2_abiss.py`, `d2_abiss_tune.py`, `d4_multicut.py` (published methods with their own code) | 2 |
| `metrics/` | `background_aware_metrics.py` (proposed metrics) | 3 |
| | `gt_free_proxies.py`, `qc_self_consistency.py`, `structural_priors.py`, `qc_bootstrap.py` (quality without GT) | 5 |
| `scaling/` | `throughput_scaling.py`, `fault_injection.py`, `storage_accounting.py`, `scan_variation.py` | 5 |
| `shared/` | `crop_segs.py` (segmentation registry), `score_designs.py`, `skeleton_scores.py`, `fig_compare_designs.py` | all |

Some studies need extra environments from `setup/setup_envs.sh`, and each docstring names its inputs. Studies whose
results are not in RESULTS.md are not in this repository.

## Outputs

To download the outputs of the reported run instead of running the pipeline (11 GB):

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('LHuang924/liconn-segmentation-view', repo_type='dataset', local_dir='outputs')"
```

The main outputs (OME-Zarr 0.5, axes z, y, x in nm, metadata with every step, parameter and git commit):

| Path | Contents |
|---|---|
| `outputs/liconn10f.zarr/raw_8nm` | raw resampled to 8 nm (865 × 1330 × 1330) |
| `outputs/liconn10f.zarr/affs` | affinities, uint8, 6 channels (offsets +1 and +10 along z, y and x) |
| `outputs/consensus10f.zarr/segmentation` | the final segmentation |
| `outputs/evaluation/consensus10f.json` | the scores on the whole GT box |

`outputs/` can be a link to a larger drive (~230 GB with all studies): every path in the code stays valid.

## AI assistance

I used two AI assistants, **Claude Opus 5.6** (Anthropic) and **GPT-6.3 Astra** (OpenAI):

- **Literature review (GPT):** searching related publication and codebase on affinity prediction and affinity-to-segmentation postprocessing.
- **Scaffolding (Claude):** setting up the repository layout and the configurations of the comparative methods.
- **Coding and debugging (Claude):** real-time coding and debugging assistant, pipeline execution speed optimization.
- **Code auditing (GPT):** reviewing the code, optimizing code formatting and comments, and cleaning up the repository for publication.
- **Writing (Claude):** polishing and proofreading this README and RESULTS.md.

I developed the project, ran the code and inspected every run, and I am responsible for all results and text.
