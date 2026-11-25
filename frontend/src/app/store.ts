import { configureStore } from '@reduxjs/toolkit'
import authReducer from '../features/auth/authSlice'
import { supportApi } from './services/supportApi'

export const store = configureStore({
  reducer: {
    auth: authReducer,
    [supportApi.reducerPath]: supportApi.reducer,
  },
  middleware: (getDefaultMiddleware) =>
    getDefaultMiddleware().concat(supportApi.middleware),
})

export type RootState = ReturnType<typeof store.getState>
export type AppDispatch = typeof store.dispatch
