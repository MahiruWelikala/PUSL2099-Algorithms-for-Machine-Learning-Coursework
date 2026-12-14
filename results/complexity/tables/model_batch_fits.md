| experiment | metric | fit_type | range_used | slope | intercept | r2 | effective_gflops |
| --- | --- | --- | --- | --- | --- | --- | --- |
| model_batch | forward | log_log_all | all 13 points | 0.6922829273120145 | -12.205515984008372 | 0.8688259546514525 |  |
| model_batch | forward | log_log_compute_dominated | time > 10 x minimum (4 points) | 1.4031835827943022 | -16.92880808098399 | 0.972390160520611 |  |
| model_batch | forward | linear_time_vs_macs_all | all 13 points | 1.6049434461208362e-10 | -5.801604759759876e-05 | 0.9937574265485982 | 12.461498284154617 |
| model_batch | loss_and_grads | log_log_all | all 13 points | 0.4551031393917693 | -8.738596579979967 | 0.7420534674384376 |  |
| model_batch | loss_and_grads | log_log_compute_dominated | time > 10 x minimum (4 points) | 0.9082562105749851 | -11.552231683711508 | 0.9944863411236866 |  |
| model_batch | loss_and_grads | linear_time_vs_macs_all | all 13 points | 2.506730207919846e-10 | 0.0002740843783586309 | 0.9984970767185034 | 7.97852115748689 |
