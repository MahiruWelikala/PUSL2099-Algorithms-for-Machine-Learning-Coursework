| experiment | metric | fit_type | range_used | slope | intercept | r2 | effective_gflops |
| --- | --- | --- | --- | --- | --- | --- | --- |
| model_batch | forward | log_log_all | all 13 points | 0.6922829273120145 | -12.205515984008372 | 0.8688259546514525 | nan |
| model_batch | forward | log_log_compute_dominated | time > 10 x minimum (4 points) | 1.4031835827943022 | -16.92880808098399 | 0.972390160520611 | nan |
| model_batch | forward | linear_time_vs_macs_all | all 13 points | 1.6049434461208362e-10 | -5.801604759759876e-05 | 0.9937574265485982 | 12.461498284154615 |
| model_batch | loss_and_grads | log_log_all | all 13 points | 0.4551031393917693 | -8.738596579979967 | 0.7420534674384376 | nan |
| model_batch | loss_and_grads | log_log_compute_dominated | time > 10 x minimum (4 points) | 0.9082562105749852 | -11.552231683711508 | 0.9944863411236866 | nan |
| model_batch | loss_and_grads | linear_time_vs_macs_all | all 13 points | 2.506730207919846e-10 | 0.0002740843783586 | 0.9984970767185034 | 7.97852115748689 |
| model_width | forward | log_log_all | all 7 points | 1.4130855132369802 | -14.895667812055471 | 0.9830485437130744 | nan |
| model_width | forward | log_log_compute_dominated | time > 10 x minimum (4 points) | 1.749545933649747 | -16.950446692283972 | 0.9897282932244494 | nan |
| model_width | forward | linear_time_vs_macs_all | all 7 points | 1.2780448013119494e-10 | 1.3360937593933931e-05 | 0.9997011893619412 | 15.648903684338318 |
| model_width | loss_and_grads | log_log_all | all 7 points | 1.5391439798586473 | -13.746907054235 | 0.8729892220315602 | nan |
| model_width | loss_and_grads | log_log_compute_dominated | time > 10 x minimum (3 points) | 3.2058903882384144 | -24.123842992195005 | 0.9554764935825576 | nan |
| model_width | loss_and_grads | linear_time_vs_macs_all | all 7 points | 9.454499605026935e-10 | -0.0078344225221721 | 0.9571518238342837 | 2.115394873925009 |
| model_depth | forward | log_log_all | all 6 points | 1.256774970226923 | -10.605447488466629 | 0.9146815801450884 | nan |
| model_depth | forward | log_log_compute_dominated | time > 10 x minimum (2 points) | 1.7873623397342755 | -12.121758155313042 | 1.0 | nan |
| model_depth | forward | linear_time_vs_macs_all | all 6 points | 3.195657571384319e-10 | -0.0002020868724683 | 0.941141201787742 | 6.258492830737259 |
| model_depth | loss_and_grads | log_log_all | all 6 points | 1.0494227412456203 | -8.861049430231354 | 0.8711867709422659 | nan |
| model_depth | loss_and_grads | log_log_compute_dominated | time > 10 x minimum (2 points) | 1.3005310389813165 | -9.494980334429709 | 1.0 | nan |
| model_depth | loss_and_grads | linear_time_vs_macs_all | all 6 points | 2.7457700174844937e-10 | -0.0001827044028376 | 0.987665528026872 | 7.28393123700971 |
| optimizer_updates_sgd | update | log_log_all | all 7 points | 1.112616551905068 | -21.46044291902142 | 0.9345112796084214 | nan |
| optimizer_updates_sgd | update | log_log_compute_dominated | time > 10 x minimum (4 points) | 1.0167804864764312 | -19.90053086209342 | 0.998788010352638 | nan |
| optimizer_updates_sgd | update | linear_time_vs_macs_all | all 7 points | nan | nan | nan | nan |
| optimizer_updates_momentum | update | log_log_all | all 7 points | 1.0751939106448292 | -19.840706378828155 | 0.9685551320752828 | nan |
| optimizer_updates_momentum | update | log_log_compute_dominated | time > 10 x minimum (5 points) | 1.0075516580741266 | -18.821857712392852 | 0.9960816913813404 | nan |
| optimizer_updates_momentum | update | linear_time_vs_macs_all | all 7 points | nan | nan | nan | nan |
| optimizer_updates_rmsprop | update | log_log_all | all 7 points | 0.6488174678426593 | -12.327732677164288 | 0.8515868786120451 | nan |
| optimizer_updates_rmsprop | update | log_log_compute_dominated | time > 10 x minimum (5 points) | 0.4126873277840369 | -8.917324806464029 | 0.5897487177854898 | nan |
| optimizer_updates_rmsprop | update | linear_time_vs_macs_all | all 7 points | nan | nan | nan | nan |
| optimizer_updates_adagrad | update | log_log_all | all 7 points | 1.2633492675610862 | -21.29326770893162 | 0.8732438067822271 | nan |
| optimizer_updates_adagrad | update | log_log_compute_dominated | time > 10 x minimum (5 points) | 0.8412992234150952 | -15.179512072174534 | 0.6707235465986514 | nan |
| optimizer_updates_adagrad | update | linear_time_vs_macs_all | all 7 points | nan | nan | nan | nan |
| optimizer_updates_adam | update | log_log_all | all 7 points | 1.2380269289181518 | -20.838967624416608 | 0.9822946851481212 | nan |
| optimizer_updates_adam | update | log_log_compute_dominated | time > 10 x minimum (5 points) | 1.034310390137106 | -17.88302495346256 | 0.999460941113396 | nan |
| optimizer_updates_adam | update | linear_time_vs_macs_all | all 7 points | nan | nan | nan | nan |
| tour_build_examples | median_of_five_instances | log_log_all | all 6 points | 1.2230405659497416 | -10.006014450912136 | 0.9954048342672076 | nan |
| tour_build_examples | median_of_five_instances | log_log_compute_dominated | time > 10 x minimum (3 points) | 1.4401848535561437 | -11.164206525461324 | 0.9987996814481116 | nan |
| tour_build_examples | median_of_five_instances | linear_time_vs_macs_all | all 6 points | nan | nan | nan | nan |
